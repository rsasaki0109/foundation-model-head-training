import csv
import os
import threading
import time

import numpy as np
import pytest
import torch
from PIL import Image
from typer.testing import CliRunner

from fmht.cli import app
from fmht.inspection import Inspector, acceptance, find_part, image_score, inspect_folder, list_images


def part(seed: int, defect: bool = False) -> Image.Image:
    rng = np.random.default_rng(seed)
    a = np.full((96, 128, 3), 90, np.float32)
    a[24:72, 32:96] = (60, 120, 180)
    if defect:
        a[34:58, 44:68] = (250, 240, 20)
    return Image.fromarray(np.clip(a + rng.normal(0, 3, a.shape), 0, 255).astype(np.uint8))


@pytest.fixture
def folders(tmp_path):
    for name, seeds, bad in (("good", range(12), 0), ("ok", range(50, 56), 0), ("bad", range(90, 96), 1)):
        (tmp_path / name).mkdir()
        for s in seeds:
            part(s, bool(bad)).save(tmp_path / name / f"{s}.png")
    return tmp_path


def test_finds_and_locates_defect(folders):
    ins = Inspector.fit(folders / "good", "toy-vit", sigma=4)
    r = acceptance(ins, list_images(folders / "ok"), list_images(folders / "bad"))
    assert r["auroc"] == 1.0 and r["missed"] == 0
    v = ins.judge(part(90, True))
    assert v.ng and v.ratio > 1
    x0, y0, x1, y1 = v.box
    assert x0 < 56 / 128 < x1 and y0 < 46 / 96 < y1  # the box covers the middle of the defect


def test_save_load_same_verdict(folders):
    ins = Inspector.fit(folders / "good", "toy-vit", sigma=3)
    again = Inspector.load(ins.save(folders / "m"))
    a, b = ins.judge(part(91, True)), again.judge(part(91, True))
    assert again.threshold == pytest.approx(ins.threshold)
    assert a.score == pytest.approx(b.score, abs=2e-3) and a.ng == b.ng


def test_good_scores_exclude_the_image_itself(folders):
    ins = Inspector.fit(folders / "good", "toy-vit")
    seen = ins.judge(folders / "good" / "0.png").score  # its own patches are in the bank
    assert seen < 1e-4 < float(ins.good_scores.min())


def test_image_score_is_top_mean():
    assert image_score(torch.arange(200.0)[None]).item() == pytest.approx(199.0)


def test_too_few_good(folders):
    with pytest.raises(ValueError, match="at least 5"):
        Inspector.fit([part(0)], "toy-vit")


def test_folder_run_resumes_and_reports_unreadable(folders):
    ins = Inspector.fit(folders / "good", "toy-vit", sigma=4)
    (folders / "bad" / "broken.jpg").write_bytes(b"not an image")
    out = folders / "bad" / "out"  # results inside the watched folder must not be judged
    log = inspect_folder(ins, folders / "bad", out)
    assert log.counts() == {"OK": 0, "NG": 6, "ERROR": 1}
    assert len(list((out / "ng").iterdir())) == 6
    part(97, True).save(folders / "bad" / "97.png")
    again = []
    log = inspect_folder(ins, folders / "bad", out, on_result=lambda n, v: again.append(n))
    assert again == ["97.png"] and log.counts()["NG"] == 7
    with open(out / "results.csv", newline="", encoding="utf-8-sig") as f:
        assert len(list(csv.DictReader(f))) == 8
    assert "broken.jpg" in (out / "report.html").read_text(encoding="utf-8")


def test_watch_waits_for_complete_files(folders):
    ins = Inspector.fit(folders / "good", "toy-vit", sigma=4)
    inbox = folders / "inbox"
    inbox.mkdir()
    got, end = [], time.time() + 20
    t = threading.Thread(
        target=inspect_folder,
        args=(ins, inbox, folders / "o", True, 0.3),
        kwargs=dict(
            on_result=lambda n, v: got.append((n, v)),
            stop=lambda: len(got) >= 1 or time.time() > end,
        ),
    )
    t.start()
    data = (folders / "bad" / "90.png").read_bytes()
    with open(inbox / "a.png", "wb") as f:  # a camera writing slowly
        for i in range(0, len(data), len(data) // 8 + 1):
            f.write(data[i : i + len(data) // 8 + 1])
            f.flush()
            os.fsync(f.fileno())
            time.sleep(0.1)
    t.join(30)
    assert [(n, v is not None and v.ng) for n, v in got] == [("a.png", True)]


def test_cli(folders):
    run = CliRunner().invoke
    m = str(folders / "m")
    r = run(app, ["inspect", "fit", str(folders / "good"), "-o", m, "--backbone", "toy-vit", "--sigma", "4"])
    assert r.exit_code == 0, r.output
    r = run(app, ["inspect", "run", m, str(folders / "bad"), "-o", str(folders / "r")])
    assert r.exit_code == 0 and r.output.count("NG") == 6
    r = run(app, ["inspect", "test", m, str(folders / "ok"), str(folders / "bad")])
    assert r.exit_code == 0 and "missed defects: 0/6" in r.output
    assert run(app, ["inspect", "run", str(folders / "ok"), str(folders / "bad")]).exit_code == 1
    assert (folders / "m" / "area.jpg").exists()


def test_find_part_ignores_background_only_when_there_is_one():
    torch.manual_seed(0)
    bg, fg = torch.randn(2, 16)
    x = bg.repeat(6, 64, 1) + 0.01 * torch.randn(6, 64, 16)
    x = x.view(6, 8, 8, 16)
    x[:, 3:5, 3:5] = fg
    area = find_part(x.reshape(6, 64, 16)).view(8, 8)
    assert area[2:6, 2:6].all() and area.sum() == 16  # the part plus one patch of margin
    x[:, :, :4] = fg  # the part touches the border: no safe background
    assert find_part(x.reshape(6, 64, 16)).all()


def test_dirt_on_background_is_not_a_defect(folders):
    ins = Inspector.fit(folders / "good", "toy-vit", sigma=4)
    outside = ~ins.area.view(ins.config["grid"], -1).numpy()
    v = ins.judge(part(90, True))
    assert (v.heatmap[outside] == 0).all()


def odd_but_good(seed: int) -> Image.Image:
    a = np.asarray(part(seed)).copy()
    a[30:50, 70:90] = (30, 200, 60)  # a new label colour, for example
    return Image.fromarray(a)


def test_confirmed_good_is_learned_and_defects_still_found(folders):
    ins = Inspector.fit(
        folders / "good", "toy-vit", sigma=10
    )  # room for pixel noise: the toy model is very sensitive
    m, inbox, out = folders / "m", folders / "inbox", folders / "o"
    ins.save(m)
    inbox.mkdir()
    odd_but_good(60).save(inbox / "a.png")
    log = inspect_folder(ins, inbox, out, model_dir=m)
    assert log.counts()["NG"] == 1
    thr = ins.threshold
    (out / "ng" / "a.png.jpg").rename(out / "confirmed_good" / "a.png.jpg")
    part(1).save(out / "confirmed_good" / "stranger.jpg")
    odd_but_good(61).save(inbox / "b.png")
    part(92, True).save(inbox / "c.png")
    log = inspect_folder(ins, inbox, out, model_dir=m)
    assert [r["result"] for r in log.rows] == ["NG", "OK", "NG"]
    assert log.feedback["a.png.jpg"] == "learned" and log.feedback["stranger.jpg"].startswith("ignored")
    assert ins.threshold <= thr  # confirming photos never loosens the threshold
    again = Inspector.load(m)
    assert again.config["n_confirmed"] == 1 and not again.judge(odd_but_good(62)).ng
    inspect_folder(again, inbox, out, model_dir=m)  # a restart must not learn it twice
    assert again.config["n_confirmed"] == 1
    assert 'src="confirmed_good/a.png.jpg"' in (out / "report.html").read_text(encoding="utf-8")


def test_feedback_without_original_is_reported(folders):
    ins = Inspector.fit(folders / "good", "toy-vit", sigma=4)
    out = folders / "o"
    inspect_folder(ins, folders / "bad", out)
    (folders / "bad" / "90.png").unlink()
    (out / "ng" / "90.png.jpg").rename(out / "confirmed_good" / "90.png.jpg")
    log = inspect_folder(ins, folders / "bad", out)
    assert "missing" in log.feedback["90.png.jpg"] and ins.config["n_confirmed"] == 0


def faint(seed: int) -> Image.Image:
    a = np.asarray(part(seed), np.int16).copy()
    a[34:58, 44:68] += np.array([14, -6, 0], np.int16)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def test_missed_defect_is_learned_from_its_photo(folders):
    ins = Inspector.fit(folders / "good", "toy-vit", sigma=6)
    good = [part(s) for s in range(50, 60)]
    before = [ins.judge(faint(s)).ratio for s in range(70, 76)]
    m, inbox, out = folders / "m", folders / "inbox", folders / "o"
    ins.config["threshold"] = 1.1 * ins.judge(faint(80)).score  # make sure that this one is missed
    ins.save(m)
    (inbox / "cam").mkdir(parents=True)
    faint(80).save(inbox / "cam" / "x.png")
    log = inspect_folder(ins, inbox, out, model_dir=m)
    assert log.counts()["OK"] == 1
    ins.config["threshold"] = None
    faint(80).save(out / "confirmed_bad" / "x.png")
    part(1).save(out / "confirmed_bad" / "stranger.png")
    log = inspect_folder(ins, inbox, out, model_dir=m)
    assert log.feedback["confirmed_bad/x.png"] == "learned"
    assert log.feedback["confirmed_bad/stranger.png"].startswith("ignored")
    after = [ins.judge(faint(s)).ratio for s in range(70, 76)]
    assert np.mean(after) > np.mean(before)
    assert not any(ins.judge(g).ng for g in good)

    again = Inspector.load(m)
    assert again.config["n_defects"] == 1 and again.threshold == pytest.approx(ins.threshold, abs=1e-3)
    assert again.judge(faint(70)).score == pytest.approx(ins.judge(faint(70)).score, abs=1e-2)
    inspect_folder(again, inbox, out, model_dir=m)  # a restart must not learn it twice
    assert again.config["n_defects"] == 1
    again.add_good(faint(81))  # both kinds of feedback work together
    assert again.config["n_confirmed"] == 1 and again.head is not None


def test_same_file_name_in_two_folders_is_not_guessed(folders):
    ins = Inspector.fit(folders / "good", "toy-vit", sigma=6)
    inbox, out = folders / "inbox", folders / "o"
    for i, cam in enumerate(("a", "b")):
        (inbox / cam).mkdir(parents=True)
        part(60 + i).save(inbox / cam / "x.png")
    log = inspect_folder(ins, inbox, out)
    part(60).save(out / "confirmed_bad" / "x.png")
    part(61).save(out / "confirmed_bad" / "b__x.png")
    log = inspect_folder(ins, inbox, out)
    assert "ambiguous" in log.feedback["confirmed_bad/x.png"]
    assert log.feedback["confirmed_bad/b__x.png"] == "learned"


def test_cli_fit_with_defect_photos(folders):
    run = CliRunner().invoke
    args = ["inspect", "fit", str(folders / "good"), "-o", str(folders / "m"), "--backbone", "toy-vit"]
    r = run(app, [*args, "--bad", str(folders / "bad")])
    assert r.exit_code == 0 and "6 photos of defects" in " ".join(r.output.split())
    (folders / "none").mkdir()
    assert run(app, [*args, "--bad", str(folders / "none")]).exit_code == 1
