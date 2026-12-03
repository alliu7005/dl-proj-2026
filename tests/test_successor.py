"""Successor attention in the note labeller: targets, loss, decoding, training end to end, the recipes and the batch.

    python -m tests.test_successor
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.batch_env import batch_env  # noqa: E402


def _rows(notes):
    """(bar, position, length, staff) or None (to delete) -> label rows."""
    out = np.full((len(notes), 8), -1, np.int32)
    for k, n in enumerate(notes):
        if n is None:
            out[k, 0] = 0
            continue
        p, d = Fraction(n[1]), Fraction(n[2])
        out[k] = (1, n[0], p.numerator, p.denominator, d.numerator, d.denominator, n[3], 0)
    return out


def test_targets():
    from src.notelabels import Window, bar_starts, written_spans
    assert bar_starts({0: 3.0, 2: 4.0}, 2).tolist() == [0, 3, 6, 10]      # bar 1 unknown: as the one before
    win = Window([("3/4", 0), ("4/4", 0)])
    on, end = written_spans(_rows([(0, 0, 1, 0), (0, "3/2", "3/2", 0), None, (1, 0, 4, 1), (1, 1, 0, 0)]), win)
    assert on.tolist() == [0, 1.5, -1, 3, -1] and end.tolist() == [1, 3, -1, 7, -1]   # a deleted and a grace note: none


def test_loss():
    import torch

    from src.labeller import successor_loss
    # notes: 0 (staff 0, 0-1), 1 (staff 1, 0-2), 2 (staff 0, 1-2), 3 (staff 0, 2-3.5, ends nowhere), 4 (staff 1, 2-4),
    # 5 (staff 0, 4-5, past the last onset: nothing to learn)
    on = torch.tensor([[0, 0, 1, 2, 2, 4.0]])
    end = torch.tensor([[1, 2, 2, 3.5, 4, 5.0]])
    staff = torch.tensor([[0, 1, 0, 0, 1, 0]])
    right = {0: 2, 1: 4, 2: 3, 3: 6, 4: 5}                          # 1 and 2 end on two notes: their own staff's
    lg = torch.zeros(1, 6, 7)
    flat = successor_loss(lg, on, end, staff).item()
    for i, j in right.items():
        lg[0, i, j] = 20
    assert successor_loss(lg, on, end, staff).item() < 1e-4 < flat
    for i, j in right.items():
        bad = lg.clone()
        bad[0, i, j], bad[0, i, (j + 1) % 7] = 0, 20
        assert successor_loss(bad, on, end, staff).item() > 1, (i, j)
    bad = lg.clone()
    bad[0, 5] = torch.randn(7) * 9
    assert abs(successor_loss(bad, on, end, staff).item() - successor_loss(lg, on, end, staff).item()) < 1e-6
    assert successor_loss(lg, on, torch.full_like(end, -1), staff).item() == 0


def test_lengths():
    from src.labeller import successor_lengths
    durs = np.array([0.5, 1.0, 2.0])
    start, use = np.array([0.0, 1.0, 2.0]), np.ones(3, bool)
    dl = np.log(np.array([[0.5, 0.4, 0.1]] * 3))                     # the length head alone: an eighth
    sc = np.full((3, 4), -1e4)
    sc[:, 3] = 0                                                     # nobody: the length head decides
    assert successor_lengths(sc, dl, start, use, durs, 1.0).tolist() == [0, 0, 0]
    sc[0, 1], sc[0, 3] = 5, 0                                        # note 0 leads into note 1: a quarter
    assert successor_lengths(sc, dl, start, use, durs, 1.0).tolist() == [1, 0, 0]
    sc[0, 1], sc[0, 2] = 0, 5                                        # into note 2: a half
    assert successor_lengths(sc, dl, start, use, durs, 1.0).tolist() == [2, 0, 0]
    assert successor_lengths(sc, dl, start, np.array([True, True, False]), durs, 1.0).tolist() == [0, 0, 0]  # note 2 not written
    assert successor_lengths(sc, dl, start, use, durs, 0.0).tolist() == [0, 0, 0]


def test_model():
    import torch

    from src.labeller import build_labeller, item_bar_starts
    from src.notelabels import N_GRID_FEATURES, Window, grid_features
    cfg = dict(n_sub=9, n_dur=11, n_features=10 + N_GRID_FEATURES, d_model=128, n_heads=4, enc_layers=1, ff=64, dropout=0.0)
    n, on = 8, np.arange(8) * 0.5 + 0.1
    x = np.zeros((2, n, 10 + N_GRID_FEATURES), np.float32)
    x[..., 0], x[..., 1] = 60 + np.arange(n), on
    win = Window([("3/4", 0), ("3/4", 0)])
    gf, bars, _ = grid_features(on, np.array([0.0, 4.0]), np.array([0.0, 8.0]), win)
    x[..., 10:] = gf
    mask = torch.ones(2, n, dtype=torch.bool)
    mask[1, 6:] = False
    plain, m = build_labeller(cfg).eval(), build_labeller({**cfg, "successor": True, "rope": "time"}).eval()
    assert "succ" not in plain(torch.from_numpy(x), mask)
    s = m(torch.from_numpy(x), mask)["succ"].detach()
    assert s.shape == (2, n, n + 1) and torch.isfinite(s).all()
    ok = s[..., :-1] > -5e3
    assert ok[0].tolist() == [[j > i for j in range(n)] for i in range(n)]       # only notes played later
    assert not ok[1, :, 6:].any()                                                # never padding
    assert item_bar_starts(torch.from_numpy(x[0]), bars)[:3].tolist() == [0, 3, 6]


def _toy(tmp: Path):
    """tests/test_hypotheses.py's toy windows with labels, for the labeller."""
    from src.notelabels import build_split
    from tests.test_hypotheses import _toy as toy
    data = toy(tmp)
    for s in ("train", "val", "train_transcribed", "test", "test_periscope", "test_transcribed"):
        build_split(data / s, data / "vocab.json")
    return data


def test_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        _toy(tmp)
        env = batch_env(OMP_NUM_THREADS="1")

        def run(*cmd):
            r = subprocess.run([sys.executable, *cmd], cwd=tmp, env=env, capture_output=True, text=True)
            assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-3000:]
            return r.stdout
        common = ["--size", "small", "--max-steps", "60", "--epochs", "1000", "--patience", "0", "--eval-every", "30", "--eval-loss-windows", "8",
                  "--eval-decode-windows", "8", "--workers", "0", "--batch-notes", "256", "--warmup", "5", "--lr", "1e-3", "--device", "cpu"]
        for name, flags in (("plain", []), ("succ", ["--successor", "--rope", "time_pitch_grid"])):
            run("scripts/train_labeller.py", "--name", name, *common, *flags)
        cfg = json.loads((tmp / "outputs/runs/succ/config.json").read_text())["model"]
        assert cfg["successor"] is True and cfg["rope"] == "time_pitch_grid"
        assert "successor" not in json.loads((tmp / "outputs/runs/plain/config.json").read_text())["model"]
        out = run("scripts/tune_successor.py", "--run", "outputs/runs/succ", "--device", "cpu", "--windows", "8")
        assert out.count("weight ") == 5 and out.count("<- kept") == 1
        from src.labeller import load_labeller
        w = json.loads((tmp / "outputs/runs/succ/succ.json").read_text())["weight"]
        assert load_labeller(tmp / "outputs/runs/succ/best.pt", "cpu").succ_weight == w
        run("scripts/eval_labeller.py", "--run", "succ", "--device", "cpu", "--conditions", "periscope")
        # trained, it points at the next note: every toy note is a quarter that leads into the next
        import torch

        from scripts.train import TruncatingCollate
        from src.dataset import ScoreSegmentDataset
        ds = ScoreSegmentDataset(str(tmp / "data/processed/train"), str(tmp / "data/processed/vocab.json"), notelabels=True,
                                 context_before=64, context_after=32)
        m = load_labeller(tmp / "outputs/runs/succ/best.pt", "cpu")
        b = TruncatingCollate(1024, 10 ** 9)([ds[i] for i in range(len(ds))])
        with torch.no_grad():
            s = m(b["notes"], b["note_mask"])["succ"].argmax(-1)
        eq = (b["score_on"][:, None] - b["score_end"][..., None]).abs() < 1e-3
        eq &= (b["score_end"][..., None] >= 0) & (b["score_on"][:, None] >= 0)
        has = eq.any(-1)
        hit = torch.gather(eq, 2, s.clamp(max=eq.shape[2] - 1)[..., None])[..., 0] & (s < eq.shape[2])
        assert has.sum() > 100 and hit[has].float().mean() > 0.8, hit[has].float().mean()


def test_recipes_and_batch():
    get = 'eval "$(sed -n "/^nl_flags()/,/^}/p" pace/v2_jobs.sh)"; for n in nl_gq_p20k nl_gq_s_p20k nl_gq_s_p20k_s1 nl_gq_tpgs_p20k nl_gq_tpgs_p20k_s1; do nl_flags $n; done'
    r = subprocess.run(["bash", "-c", get], cwd=ROOT, capture_output=True, text=True)
    base, s, s1, g, g1 = r.stdout.strip().splitlines()
    assert (s, s1) == (base + " --successor", base + " --successor --seed 1")
    assert (g, g1) == (base + " --successor --rope time_pitch_grid", base + " --successor --rope time_pitch_grid --seed 1")
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        (tmp / "pace").symlink_to(ROOT / "pace")
        for f in ("bd/MIDI2ScoreTF.ckpt", "outputs/runs/pm2s_hos/best.pt", "outputs/runs/meter_v4_gq_pmhs/best.pt",
                  "data/processed/train/notelabels.npz", "data/processed/train_gangqinpu/notelabels.npz",
                  "outputs/system_eval/manifest.json", "outputs/system_eval_gangqinpu/manifest.json"):
            (tmp / f).parent.mkdir(parents=True, exist_ok=True)
            (tmp / f).write_text("x")
        (tmp / "bin").mkdir()
        (tmp / "bin" / "sbatch").write_text('#!/bin/bash\nn=$(( $(cat "$SUBMITS.n" 2>/dev/null || echo 100) + 1 ))\n'
                                            'echo $n > "$SUBMITS.n"\nprintf "%s\\t%s\\n" "$n" "$*" >> "$SUBMITS"\necho $n\n')
        (tmp / "bin" / "squeue").write_text('#!/bin/bash\ncase "$*" in *"-n w_report"*) echo $WREPORT ;; *"-n hreport"*) echo $HREPORT ;; *) echo "" ;; esac\n')
        for f in (tmp / "bin").iterdir():
            f.chmod(0o755)
        for wrep, hrep, dep in (("", "", None), ("", "900", "900"), ("950", "900", "950")):
            jobs = tmp / f"jobs{wrep}{hrep}.txt"
            r = subprocess.run(["bash", "pace/successor.sh"], cwd=tmp, capture_output=True, text=True,
                               env=batch_env(SUBMITS=str(jobs), USER="me", BD=str(tmp / "bd"), WREPORT=wrep, HREPORT=hrep,
                                             PATH=f"{tmp / 'bin'}:{os.environ['PATH']}"))
            assert r.returncode == 0, r.stdout + r.stderr
            by = {ln.split("-J ")[1].split()[0]: ln.split("\t") for ln in jobs.read_text().splitlines()}
            assert list(by) == ["y_train0", "y_train1", "y_asap", "y_gq", "y_score", "y_report"]
            assert (f"--dependency=afterany:{dep}" in by["y_train0"][1]) == (dep is not None), by["y_train0"]
            assert "nl_gq_p20k nl_gq_s_p20k nl_gq_tpgs_p20k" in by["y_train0"][1]
            assert "afterok:101:102" in by["y_asap"][1] and "nl_gq_tpgs_p20k_s1+meter_v4_gq_pmhs" in by["y_gq"][1]
            assert "borrow_report.py --workers 8 --successor" in by["y_report"][1]


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}", flush=True)
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
