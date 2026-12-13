"""Closed-form and full-batch heads: seconds on a CPU, no hyper-parameter babysitting.

* ``ridge``  -- ridge regression on one-hot / standardised targets. One eigendecomposition
               of the D x D covariance gives the solution for *every* regularisation
               strength, which is then selected on the validation split.
* ``logreg`` -- full-batch L-BFGS on the task loss (multinomial logistic regression for
               classification), with a warm-started weight-decay path.
* ``ncm``    -- nearest class mean (a.k.a. prototype classifier); zero hyper-parameters.
* ``knn``    -- cosine k-NN with temperature-weighted voting (DINO evaluation protocol).

ridge/logreg/ncm all export a :class:`~fmht.heads.sgd.LinearHead`, so inference, saving
and ONNX export are identical to SGD-trained probes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..tasks import Task
from .sgd import Head, LinearHead


def _targets_matrix(task: Task, y: torch.Tensor) -> torch.Tensor:
    if task.name == "classification":
        return F.one_hot(y, task.out_dim).double()
    if task.name == "multilabel":
        return y.double()
    if task.name in ("regression", "policy"):
        return task._norm(y).double()  # type: ignore[attr-defined]
    raise ValueError(f"closed-form heads do not support task {task.name!r}")


def _evaluate(task: Task, pred: torch.Tensor, y: torch.Tensor, batch: dict[str, torch.Tensor]) -> float:
    return task.metrics(pred.float(), y, batch)[task.primary]


def fit_ridge(
    head: LinearHead,
    task: Task,
    train: dict[str, torch.Tensor],
    y: torch.Tensor,
    val: dict[str, torch.Tensor],
    yv: torch.Tensor,
    lambdas: list[float] | None = None,
    **_: Any,
) -> tuple[LinearHead, dict[str, Any]]:
    with torch.no_grad():
        x = head.concat_vectors(head.normed(train)).double()
        xv = head.concat_vectors(head.normed(val)).double()
        t = _targets_matrix(task, y)
        xm, tm = x.mean(0), t.mean(0)
        xc, tc = x - xm, t - tm
        n, d = xc.shape
        if d <= n:
            evals, evecs = torch.linalg.eigh(xc.T @ xc)
            proj = evecs.T @ (xc.T @ tc)  # (d, k)

            def solve(lam: float) -> torch.Tensor:
                return evecs @ (proj / (evals.clamp(min=0) + lam)[:, None])
        else:  # kernel form when there are fewer samples than dimensions
            evals, evecs = torch.linalg.eigh(xc @ xc.T)
            proj = evecs.T @ tc

            def solve(lam: float) -> torch.Tensor:
                return xc.T @ (evecs @ (proj / (evals.clamp(min=0) + lam)[:, None]))

        scale = float(evals.clamp(min=0).mean()) + 1e-8
        grid = lambdas or [scale * f for f in np.logspace(-5, 2, 22)]
        best: tuple[float, float, torch.Tensor] | None = None
        path = []
        for lam in grid:
            w = solve(lam)
            pred = (xv - xm) @ w + tm
            score = _evaluate(task, pred, yv, val)
            path.append({"lambda": lam, task.primary: score})
            if best is None or task.better(score, best[1]):
                best = (lam, score, w)
        assert best is not None
        lam, score, w = best
        head.fc.weight.copy_(w.T.float())
        head.fc.bias.copy_((tm - xm @ w).float())
    return head, {"lambda": lam, "val": score, "path": path}


def fit_ncm(head: LinearHead, task: Task, train, y, val, yv, **_: Any) -> tuple[LinearHead, dict[str, Any]]:
    """Euclidean nearest class mean in standardised feature space, written as a linear layer:
    argmin_c ||x - mu_c||^2 == argmax_c (x . mu_c - ||mu_c||^2 / 2)."""
    if task.name != "classification":
        raise ValueError("ncm requires a classification task")
    with torch.no_grad():
        x = head.concat_vectors(head.normed(train))
        c = task.out_dim
        mu = (
            torch.zeros(c, x.shape[1]).index_add_(0, y, x)
            / torch.bincount(y, minlength=c).clamp(min=1)[:, None]
        )
        tau = 1.0 / x.shape[1] ** 0.5  # temperature so logits give sensible probabilities
        head.fc.weight.copy_(mu * tau)
        head.fc.bias.copy_(-0.5 * (mu**2).sum(-1) * tau)
        score = _evaluate(task, head(val), yv, val)
    return head, {"val": score}


def fit_lbfgs(
    head: Head,
    task: Task,
    train,
    y,
    val,
    yv,
    weight_decays: list[float] | None = None,
    max_iter: int = 100,
    **_: Any,
) -> tuple[Head, dict[str, Any]]:
    params = [p for p in head.parameters() if p.requires_grad]
    wds = weight_decays or [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5]
    best_state, best_score, best_wd, path = None, None, None, []
    for wd in wds:  # strong -> weak regularisation, warm-started
        opt = torch.optim.LBFGS(
            params, lr=1, max_iter=max_iter, history_size=20, line_search_fn="strong_wolfe"
        )

        def closure(opt: torch.optim.LBFGS = opt, wd: float = wd) -> torch.Tensor:
            opt.zero_grad()
            loss = task.loss(head(train), y, train)
            reg = sum((p**2).sum() for _, p in head.named_parameters() if p.requires_grad and p.dim() > 1)
            loss = loss + wd * 0.5 * reg
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            score = _evaluate(task, head(val), yv, val)
        path.append({"weight_decay": wd, task.primary: score})
        if best_score is None or task.better(score, best_score):
            best_score, best_wd = score, wd
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    assert best_state is not None
    head.load_state_dict(best_state)
    return head, {"weight_decay": best_wd, "val": best_score, "path": path}


class KNNHead(Head):
    """Cosine k-NN over a stored feature bank (bank is saved with the head)."""

    def __init__(
        self,
        inputs,
        out_dim,
        stats=None,
        k: int = 20,
        temperature: float = 0.07,
        task_name: str = "classification",
        bank_size: int = 0,
        **_: Any,
    ):
        super().__init__(inputs, out_dim, stats)
        self.k, self.temperature, self.task_name = k, temperature, task_name
        tdim = out_dim
        self.register_buffer("bank", torch.zeros(bank_size, self.vector_dim))
        self.register_buffer("bank_y", torch.zeros(bank_size, tdim))

    def set_bank(self, x: torch.Tensor, ty: torch.Tensor) -> None:
        self.bank = F.normalize(x, dim=-1).contiguous()
        self.bank_y = ty.float().contiguous()

    def forward(self, batch):
        q = F.normalize(self.concat_vectors(self.normed(batch)), dim=-1)
        out = []
        for chunk in q.split(1024):
            sim = chunk @ self.bank.T
            s, idx = sim.topk(min(self.k, len(self.bank)), -1)
            w = (s / self.temperature).exp()
            yk = self.bank_y[idx]  # (b, k, C)
            agg = (w.unsqueeze(-1) * yk).sum(1) / w.sum(1, keepdim=True)
            out.append(agg.clamp(min=1e-6).log() if self.task_name == "classification" else agg)
        return torch.cat(out)


def fit_knn(
    head: KNNHead, task: Task, train, y, val, yv, ks: list[int] | None = None, **_: Any
) -> tuple[KNNHead, dict[str, Any]]:
    with torch.no_grad():
        x = head.concat_vectors(head.normed(train))
        if task.name == "classification":
            ty = F.one_hot(y, task.out_dim).float()
        elif task.name in ("regression", "policy"):
            ty = task._norm(y)  # type: ignore[attr-defined]
        else:
            ty = y.float()
        head.set_bank(x, ty)
        best, path = None, []
        for k in ks or [5, 10, 20, 50]:
            head.k = k
            score = _evaluate(task, head(val), yv, val)
            path.append({"k": k, task.primary: score})
            if best is None or task.better(score, best[1]):
                best = (k, score)
        assert best is not None
        head.k = best[0]
    return head, {"k": best[0], "val": best[1], "path": path}
