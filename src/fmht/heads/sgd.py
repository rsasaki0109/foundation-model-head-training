"""Gradient-trained heads over cached features.

All heads receive a dict of feature tensors and standardise their inputs with statistics
computed on the training split (stored as buffers, so a saved head is self-contained).

* ``linear``     -- the classic linear probe
* ``mlp``        -- small MLP; often +1-3 points over linear for little cost
* ``attentive``  -- cross-attention pooling over patch tokens (V-JEPA / AIM style probe)
* ``ep``         -- projection-free multi-query attentive probe, in the spirit of
                    "Efficient Probing" (Psomas et al., ICLR 2026): far fewer params / FLOPs
* ``dense``      -- per-patch linear/conv decoder for segmentation-style tasks
* ``layerfuse``  -- learned softmax weighting of the same pooled field across layers
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn


class Head(nn.Module):
    """Base class. ``inputs`` maps field name -> per-sample shape."""

    kind = "vector"  # vector heads read 1-D fields; patch heads read one (P, D) field

    def __init__(
        self,
        inputs: dict[str, tuple[int, ...]],
        out_dim: int,
        stats: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ):
        super().__init__()
        self.inputs = {k: tuple(v) for k, v in inputs.items()}
        self.out_dim = out_dim
        self._names = list(self.inputs)
        for i, name in enumerate(self._names):
            dim = self.inputs[name][-1]
            mean, std = stats[name] if stats and name in stats else (torch.zeros(dim), torch.ones(dim))
            self.register_buffer(f"mu{i}", mean.float().reshape(dim))
            self.register_buffer(f"sd{i}", std.float().reshape(dim).clamp(min=1e-6))

    def normed(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            n: (batch[n] - getattr(self, f"mu{i}")) / getattr(self, f"sd{i}")
            for i, n in enumerate(self._names)
        }

    def vector_names(self) -> list[str]:
        """Inputs consumed as a flat vector. Vector heads flatten patch grids (P*D) too, so a
        linear/ridge readout can use spatial layout; patch heads keep them as tokens."""
        if self.kind == "vector":
            return list(self._names)
        return [n for n in self._names if len(self.inputs[n]) == 1]

    def patch_names(self) -> list[str]:
        return [n for n in self._names if len(self.inputs[n]) == 2]

    def concat_vectors(self, x: dict[str, torch.Tensor]) -> torch.Tensor | None:
        names = self.vector_names()
        return torch.cat([x[n].flatten(1) for n in names], -1) if names else None

    @property
    def vector_dim(self) -> int:
        return sum(math.prod(self.inputs[n]) for n in self.vector_names())


COND_INPUTS = ("task_onehot",)  # conditioning inputs (language instruction)


class SpatialSoftmax(nn.Module):
    """Patch tokens (B, P, D) -> K expected 2-D keypoints (B, 2K) (Levine et al. 2016; robomimic).

    Each of K learned channels scores every patch; a softmax over positions turns the scores
    into an attention map whose centre of mass is an (x, y) coordinate in [-1, 1]. Robot
    policies need *where* things are; a global embedding blurs exactly that.
    """

    def __init__(self, dim: int, k: int):
        super().__init__()
        self.k = k
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, k)
        self.log_temp = nn.Parameter(torch.zeros(()))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        b, p, _ = tokens.shape
        g = int(round(p**0.5))
        w = (self.proj(self.norm(tokens)).transpose(1, 2) / self.log_temp.exp()).softmax(-1)  # (B, K, P)
        lin = torch.linspace(-1.0, 1.0, g, device=tokens.device, dtype=tokens.dtype)
        ys, xs = torch.meshgrid(lin, lin, indexing="ij")
        coords = torch.stack([xs.reshape(-1), ys.reshape(-1)], -1)  # (P, 2), row-major like the tokens
        return (w @ coords).flatten(1)


class _KeypointMixin:
    """Optional spatial-softmax encoding of the (single) patch input for vector heads."""

    def _setup_keypoints(self, k: int) -> None:
        pn = self.patch_names()
        if k and len(pn) != 1:
            raise ValueError(f"keypoints={k} needs exactly one patch input (got {pn}); add 'patch' to inputs")
        self.kp = SpatialSoftmax(self.inputs[pn[0]][-1], k) if k else None

    def _flat_names(self, exclude: tuple[str, ...] = ()) -> list[str]:
        names = [n for n in self.vector_names() if n not in exclude]
        return [n for n in names if len(self.inputs[n]) == 1] if self.kp is not None else names

    def _flat_dim(self, exclude: tuple[str, ...] = ()) -> int:
        d = sum(math.prod(self.inputs[n]) for n in self._flat_names(exclude))
        return d + (2 * self.kp.k if self.kp is not None else 0)

    def _flat(self, x: dict[str, torch.Tensor], exclude: tuple[str, ...] = ()) -> torch.Tensor:
        parts = [x[n].flatten(1) for n in self._flat_names(exclude)]
        if self.kp is not None:
            parts.append(self.kp(x[self.patch_names()[0]]))
        return torch.cat(parts, -1)


class LinearHead(Head):
    """Linear readout (also the module produced by ridge / logreg / ncm).

    With a conditioning input (``task_onehot``) and ``interact=True`` (the default) the
    features are crossed with the instruction, ``[x, x (x) c, c]``, i.e. one shared plus one
    instruction-specific linear readout. "Move to the *red* goal" is linear in the goal
    positions but selected by the instruction, which a plain concatenation cannot express.
    """

    def __init__(self, inputs, out_dim, stats=None, dropout: float = 0.0, interact: bool = True, **_: Any):
        super().__init__(inputs, out_dim, stats)
        self.cond_names = [n for n in self.vector_names() if n in COND_INPUTS] if interact else []
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(self.vector_dim, out_dim)
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def concat_vectors(self, x):
        if not self.cond_names:
            return super().concat_vectors(x)
        base = torch.cat([x[n].flatten(1) for n in self.vector_names() if n not in self.cond_names], -1)
        c = torch.cat([x[n].flatten(1) for n in self.cond_names], -1)
        return torch.cat([base, (base[:, :, None] * c[:, None, :]).flatten(1), c], -1)

    @property
    def vector_dim(self) -> int:
        cond = getattr(self, "cond_names", [])
        if not cond:
            return super().vector_dim
        cd = sum(math.prod(self.inputs[n]) for n in cond)
        bd = super().vector_dim - cd
        return bd + bd * cd + cd

    def forward(self, batch):
        return self.fc(self.drop(self.concat_vectors(self.normed(batch))))


class MLPHead(_KeypointMixin, Head):
    """MLP over the concatenated vector inputs.

    With a conditioning input (``task_onehot``) and ``film=True`` (the default), the
    instruction modulates every hidden layer by FiLM (h * (1 + gamma) + beta, as in
    RT-1-style language-conditioned policies) instead of being one more concatenated
    feature: "which goal" multiplies "where things are", which plain concatenation must
    learn the hard way.
    """

    def __init__(
        self,
        inputs,
        out_dim,
        stats=None,
        hidden: int = 512,
        depth: int = 2,
        dropout: float = 0.1,
        film: bool = True,
        keypoints: int = 0,
        **_: Any,
    ):
        super().__init__(inputs, out_dim, stats)
        self._setup_keypoints(keypoints)
        self.cond_names = [n for n in self._names if n in COND_INPUTS] if film else []
        d = self._flat_dim(tuple(self.cond_names))
        cdim = sum(math.prod(self.inputs[n]) for n in self.cond_names)
        self.hidden_layers = nn.ModuleList()
        self.film = nn.ModuleList()
        for _ in range(depth - 1):
            self.hidden_layers.append(nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.LayerNorm(hidden)))
            if self.cond_names:
                f = nn.Linear(cdim, 2 * hidden)
                nn.init.zeros_(f.weight)
                nn.init.zeros_(f.bias)
                self.film.append(f)
            d = hidden
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(d, out_dim)

    def forward(self, batch):
        x = self.normed(batch)
        h = self._flat(x, tuple(self.cond_names))
        c = torch.cat([batch[n].flatten(1) for n in self.cond_names], -1) if self.cond_names else None
        for i, layer in enumerate(self.hidden_layers):
            h = layer(h)
            if c is not None:
                gamma, beta = self.film[i](c).chunk(2, -1)
                h = h * (1 + gamma) + beta
            h = self.drop(h)
        return self.out(h)


class _PatchHeadMixin:
    def _patch_and_vec(self, batch) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.normed(batch)
        pn = self.patch_names()
        if len(pn) != 1:
            raise ValueError(
                f"{type(self).__name__} needs exactly one patch field (got {pn}); extract with pool=['patch', ...]"
            )
        return x[pn[0]], self.concat_vectors(x)


class AttentiveProbe(_PatchHeadMixin, Head):
    """Learnable query tokens cross-attend to patch tokens, followed by an MLP block."""

    kind = "patch"

    def __init__(
        self,
        inputs,
        out_dim,
        stats=None,
        num_heads: int = 8,
        num_queries: int = 1,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
        **_: Any,
    ):
        super().__init__(inputs, out_dim, stats)
        d = self.inputs[self.patch_names()[0]][-1]
        num_heads = math.gcd(num_heads, d)
        self.query = nn.Parameter(torch.randn(1, num_queries, d) * 0.02)
        self.norm_kv = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, num_heads, batch_first=True, dropout=dropout)
        self.norm2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, int(d * mlp_ratio)), nn.GELU(), nn.Linear(int(d * mlp_ratio), d)
        )
        self.fc = nn.Linear(d * num_queries + self.vector_dim, out_dim)

    def pool(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        kv = self.norm_kv(tokens)
        q = self.query.expand(tokens.shape[0], -1, -1)
        z, w = self.attn(q, kv, kv, need_weights=True)
        z = z + q
        z = z + self.mlp(self.norm2(z))
        return z.flatten(1), w

    def forward(self, batch):
        tokens, vec = self._patch_and_vec(batch)
        z, _ = self.pool(tokens)
        return self.fc(z if vec is None else torch.cat([z, vec], -1))


class EfficientProbe(_PatchHeadMixin, Head):
    """Projection-free multi-query attentive pooling.

    Channels are split into ``num_queries`` groups; query ``m`` scores every token using
    only its group's channels and pools that group. No key/value/output projections, so
    the probe adds ~D parameters plus the classifier, and runs at essentially the cost of
    one matrix product -- ideal for CPU training on patch tokens.
    """

    kind = "patch"

    def __init__(self, inputs, out_dim, stats=None, num_queries: int = 8, dropout: float = 0.0, **_: Any):
        super().__init__(inputs, out_dim, stats)
        d = self.inputs[self.patch_names()[0]][-1]
        m = math.gcd(num_queries, d)
        self.m, self.dg = m, d // m
        self.query = nn.Parameter(torch.randn(m, self.dg) * 0.02)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(d + self.vector_dim, out_dim)
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def pool(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, p, d = tokens.shape
        x = self.norm(tokens).view(b, p, self.m, self.dg)
        logits = torch.einsum("bpmd,md->bmp", x, self.query) / math.sqrt(self.dg)
        w = logits.softmax(-1)
        z = torch.einsum("bmp,bpmd->bmd", w, x).reshape(b, d)
        return z, w

    def forward(self, batch):
        tokens, vec = self._patch_and_vec(batch)
        z, _ = self.pool(tokens)
        z = self.drop(z)
        return self.fc(z if vec is None else torch.cat([z, vec], -1))


class DenseHead(_PatchHeadMixin, Head):
    """Patch tokens -> (B, C, g, g) logits. ``conv=True`` adds a 3x3 conv refinement layer."""

    kind = "patch"

    def __init__(self, inputs, out_dim, stats=None, conv: bool = False, hidden: int = 256, **_: Any):
        super().__init__(inputs, out_dim, stats)
        d = self.inputs[self.patch_names()[0]][-1]
        if conv:
            self.net = nn.Sequential(
                nn.Conv2d(d, hidden, 3, padding=1),
                nn.GELU(),
                nn.BatchNorm2d(hidden),
                nn.Conv2d(hidden, out_dim, 1),
            )
        else:
            self.net = nn.Sequential(nn.BatchNorm2d(d), nn.Conv2d(d, out_dim, 1))

    def forward(self, batch):
        tokens, _ = self._patch_and_vec(batch)
        b, p, d = tokens.shape
        g = int(round(p**0.5))
        return self.net(tokens.transpose(1, 2).reshape(b, d, g, g))


class LayerFusionHead(Head):
    """Softmax-weighted sum of same-dim vector fields (e.g. cls@6, cls@9, cls) + linear/MLP."""

    def __init__(self, inputs, out_dim, stats=None, hidden: int = 0, **_: Any):
        super().__init__(inputs, out_dim, stats)
        dims = {self.inputs[n][-1] for n in self.vector_names()}
        if len(dims) != 1:
            raise ValueError("layerfuse needs vector inputs of identical dimension")
        d = dims.pop()
        self.alpha = nn.Parameter(torch.zeros(len(self.vector_names())))
        self.out = (
            nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, out_dim))
            if hidden
            else nn.Linear(d, out_dim)
        )

    def forward(self, batch):
        x = self.normed(batch)
        stack = torch.stack([x[n] for n in self.vector_names()], 0)
        w = self.alpha.softmax(0).view(-1, 1, 1)
        return self.out((w * stack).sum(0))

    def layer_weights(self) -> dict[str, float]:
        return dict(zip(self.vector_names(), self.alpha.softmax(0).tolist()))


class FlowPolicyHead(_KeypointMixin, Head):
    """Conditional flow-matching (rectified flow) head for multimodal action chunks.

    A regression head averages the modes of a multimodal demonstration distribution (go left
    *or* right around an obstacle becomes "go straight"). This head instead learns a velocity
    field v(x_t, t | features) that transports Gaussian noise to the (normalised) action chunk,
    as in diffusion / flow-matching policies (pi0, Diffusion Policy), but on cached frozen
    features so it trains on a CPU. ``forward`` integrates ``steps`` Euler steps from
    ``noise_scale`` x N(0, I) (0 = deterministic, the default for evaluation); ``sample`` draws
    several stochastic chunks.
    """

    def __init__(
        self,
        inputs,
        out_dim,
        stats=None,
        hidden: int = 512,
        depth: int = 3,
        steps: int = 10,
        time_dim: int = 64,
        noise_scale: float = 0.0,
        dropout: float = 0.0,
        keypoints: int = 0,
        **_: Any,
    ):
        super().__init__(inputs, out_dim, stats)
        self.steps, self.time_dim, self.noise_scale = steps, time_dim, noise_scale
        self._setup_keypoints(keypoints)
        self.cond = nn.Sequential(nn.Linear(self._flat_dim(), hidden), nn.GELU(), nn.LayerNorm(hidden))
        layers: list[nn.Module] = []
        d = out_dim + hidden + time_dim
        for _ in range(depth - 1):
            layers += [nn.Linear(d, hidden), nn.GELU(), nn.LayerNorm(hidden), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, out_dim))
        self.vel = nn.Sequential(*layers)
        freqs = torch.exp(torch.linspace(0, math.log(1000.0), time_dim // 2))
        self.register_buffer("freqs", freqs, persistent=False)

    def _temb(self, t: torch.Tensor) -> torch.Tensor:
        a = t[:, None] * self.freqs[None] * math.pi
        return torch.cat([a.sin(), a.cos()], -1)

    def velocity(self, x: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.vel(torch.cat([x, c, self._temb(t)], -1))

    def condition(self, batch) -> torch.Tensor:
        return self.cond(self._flat(self.normed(batch)))

    def integrate(self, c: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        dt = 1.0 / self.steps
        for k in range(self.steps):
            t = torch.full((x.shape[0],), k * dt, dtype=x.dtype, device=x.device)
            x = x + dt * self.velocity(x, t, c)
        return x

    def forward(self, batch):
        c = self.condition(batch)
        x = torch.randn(c.shape[0], self.out_dim, device=c.device) * self.noise_scale
        return self.integrate(c, x)

    @torch.no_grad()
    def sample(self, batch, n: int = 8, noise_scale: float = 1.0) -> torch.Tensor:
        """(B, n, out_dim) stochastic samples in the head's normalised output space."""
        c = self.condition(batch)
        b = c.shape[0]
        c = c.repeat_interleave(n, 0)
        x = torch.randn(b * n, self.out_dim, device=c.device) * noise_scale
        return self.integrate(c, x).view(b, n, -1)

    def training_loss(self, batch, target, task) -> torch.Tensor:
        """Flow-matching loss: regress v = x1 - x0 at x_t = (1 - t) x0 + t x1."""
        x1 = task._norm(target)  # (B, out_dim) standardised targets (Regression / Policy)
        x0 = torch.randn_like(x1)
        t = torch.rand(x1.shape[0], device=x1.device)
        xt = (1 - t[:, None]) * x0 + t[:, None] * x1
        err = (self.velocity(xt, t, self.condition(batch)) - (x1 - x0)) ** 2
        pad = batch.get("action_pad")
        if pad is None or "shape" not in task.cfg:
            return err.mean()
        shape = task.cfg["shape"]
        w = (1 - pad).unsqueeze(-1).expand(len(x1), *shape).reshape(len(x1), -1)
        return (err * w).sum() / w.sum().clamp(min=1)
