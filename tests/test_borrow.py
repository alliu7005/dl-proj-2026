"""pace/borrow.sh: time-pitch rotary attention in the labeller, the decoder's history hidden in training, the report
and the job graph. CPU, toy data.

    python -m tests.test_borrow
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.batch_env import batch_env  # noqa: E402


def test_rope():
    import numpy as np
    import torch

    from src.labeller import build_labeller
    from src.notelabels import N_GRID_FEATURES, Window, grid_features
    cfg = dict(n_sub=9, n_dur=11, n_features=10 + N_GRID_FEATURES, d_model=256, n_heads=4, enc_layers=2, ff=64, dropout=0.0)

    def make(**kw):
        torch.manual_seed(0)
        m = build_labeller({**cfg, **kw}).eval()
        with torch.no_grad():   # large weights: the differences are far above rounding
            for p in m.parameters():
                if p.dim() == 2:
                    p.mul_(8)
        return m
    n = 12
    on = np.arange(n) * 0.25 + 0.1                                   # eighths at 120 bpm
    win = Window([("4/4", 0)] * 4)
    grid = lambda q0: grid_features(on, np.array([0.0, 10.0]), np.array([0.0, 20.0]) + q0, win)[0]  # noqa: E731

    def notes(q0=0.0, has=True):
        x = np.zeros((1, n, 10 + N_GRID_FEATURES), np.float32)
        x[0, :, 0] = 60 + (np.arange(n) * 5) % 13
        x[0, :, 1] = on
        if has:
            x[0, :, 10:] = grid(q0)
        return torch.from_numpy(x)
    mask = torch.ones(1, n, dtype=torch.bool)
    out = lambda m, x: m(x, mask)["dur"].detach()                    # noqa: E731
    old, time, tp, tpg = make(), make(rope="time"), make(rope="time_pitch"), make(rope="time_pitch_grid")
    assert set(old.state_dict()) == set(tpg.state_dict())            # buffers are not saved: one checkpoint layout
    x = notes()
    assert torch.equal(out(old, x), out(time, x))                    # off: exactly as before
    assert not torch.allclose(out(tp, x), out(time, x)) and not torch.allclose(out(tpg, x), out(tp, x))
    for m in (time, tp, tpg):                                        # every other way to see pitch and grid switched off
        with torch.no_grad():
            m.embed.pitch.weight.fill_(0.1)
            m.embed.flags.weight.zero_()
    y = x.clone()
    y[0, 3, 0] += 12                                                 # one note an octave up: only pitch attention sees it
    z = x.clone()
    z[0, 6:, 10:] = torch.from_numpy(grid(1.0))[6:]                  # the later notes one beat on: only grid attention does
    seen = lambda m, v: (out(m, x) - out(m, v)).abs().max().item() > 1e-3  # noqa: E731
    assert [seen(m, y) for m in (time, tp, tpg)] == [False, True, True]
    assert [seen(m, z) for m in (time, tp, tpg)] == [False, False, True]
    # distances only: every note up a fourth, or the whole window one bar on, changes nothing
    up = x.clone()
    up[..., 0] += 5
    assert torch.allclose(out(tpg, x), out(tpg, up), atol=1e-2 * out(tpg, x).abs().max().item())
    assert torch.allclose(out(tpg, x), out(tpg, notes(4.0)), atol=1e-2 * out(tpg, x).abs().max().item())
    none = out(tpg, notes(has=False))                                # no grid: defined, no rotation by it
    assert torch.isfinite(none).all()
    tpg.train()(x, mask)["dur"].sum().backward()


def test_flags():
    get = 'eval "$(sed -n "/^nl_flags()/,/^}/p" pace/v2_jobs.sh)"; for n in nl_gq_p20k nl_gq_p20k_s1 nl_gq_tp_p20k nl_gq_tp_p20k_s1 nl_gq_tpg_p20k nl_gq_tpg_p20k_s1; do nl_flags $n; done'
    r = subprocess.run(["bash", "-c", get], cwd=ROOT, capture_output=True, text=True)
    base, s1, tp, tp1, g, g1 = r.stdout.strip().splitlines()
    for a, b, flag in ((base, s1, ""), (tp, tp1, " --rope time_pitch"), (g, g1, " --rope time_pitch_grid")):
        assert (a, b) == (base + flag, base + flag + " --seed 1"), r.stdout + r.stderr


def test_history_mask_end_to_end():
    from tests.test_hypotheses import _toy
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        _toy(tmp)
        tiny = ("--workers 0 --eval-every 2 --eval-loss-windows 4 --eval-decode-windows 1 --batch-tokens 256 --d-model 32 "
                "--enc-layers 1 --dec-layers 1 --warmup 1 --device cpu")
        env = batch_env(OMP_NUM_THREADS="1", STEPS="4", SEEDS="0 1", TRAIN_ARGS=tiny, EVAL_ARGS="--device cpu",
                        PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}")
        for cmd in (["pace/hypotheses.sh", "run", "hyp_real"], ["pace/borrow.sh", "hist", "hist50"], ["pace/borrow.sh", "hist", "metr50"]):
            r = subprocess.run(["bash", *cmd], cwd=tmp, env=env, capture_output=True, text=True)
            logs = "".join(p.read_text()[-2500:] for p in (tmp / "outputs").glob("borrow/*.log"))
            assert r.returncode == 0, r.stdout + r.stderr + logs
        args = {n: json.loads((tmp / "outputs/runs" / n / "config.json").read_text())["args"] for n in ("hyp_real_s1", "hist50_s1", "metr50_s1")}
        assert [(a["history_mask"], a["history_mask_kind"]) for a in args.values()] == [(0.0, "all"), (0.5, "all"), (0.5, "metrical")]
        same = [{k: v for k, v in a.items() if k not in ("name", "history_mask", "history_mask_kind")} for a in args.values()]
        assert same[0] == same[1] == same[2]                         # nothing else differs from hyp_real
        r = subprocess.run([sys.executable, "scripts/borrow_report.py"], cwd=tmp, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        rep = (tmp / "outputs/borrow/report.md").read_text()
        assert rep.count("| periscope | chained | bar F1 |") == 3 and rep.count("| real | guarded |") == 9 and "no result yet" in rep


def test_report_pieces():
    from scripts.borrow_report import system, verdict, word
    s = {("v2_nl_gq_tp_p20k_meter_v4_gq_pmhs_d95_tidy_pm_rpm_hos", "real"): {}, ("v2_nl_gq_p20k_meter_v4_gq_pmhs_d95_tidy_pm_rpm_hos", "real"): {},
         ("v2_nl_gq_p20k_s1_meter_v4_gq_pmhs_d95_tidy_pm_rpm_hos", "real"): {}, ("v2_nl_gq_p20k_meter_v4_gq_d95_tidy", "real"): {}}
    assert system(s, "nl_gq_p20k") == "v2_nl_gq_p20k_meter_v4_gq_pmhs_d95_tidy_pm_rpm_hos" and system(s, "nl_gq_tp_p20k_s1") is None
    assert (word(-2, -1, -1), word(1, 2, -1), word(-1, 1, -1), word(1, 2, 1)) == ("better", "worse", "level", "better")
    assert verdict(["better", "level"]) == "worth a full run" and verdict(["better", "worse"]) == "not worth a full run"
    assert verdict([]) == "no result yet"


def test_batch():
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
        (tmp / "bin" / "squeue").write_text('#!/bin/bash\ncase "$*" in *"-n hreport"*) echo $HREPORT ;; *) echo $QUEUED ;; esac\n')
        for f in (tmp / "bin").iterdir():
            f.chmod(0o755)
        for hreport in ("", "900"):
            jobs = tmp / f"jobs{hreport}.txt"
            r = subprocess.run(["bash", "pace/borrow.sh"], cwd=tmp, capture_output=True, text=True,
                               env=batch_env(SUBMITS=str(jobs), USER="me", BD=str(tmp / "bd"), HREPORT=hreport,
                                             QUEUED="h_hyp_real", PATH=f"{tmp / 'bin'}:{os.environ['PATH']}"))
            assert r.returncode == 0, r.stdout + r.stderr
            by = {ln.split("-J ")[1].split()[0]: ln.split("\t") for ln in jobs.read_text().splitlines()}
            assert list(by) == ["w_train0", "w_train1", "w_asap", "w_gq", "w_score", "w_hist50", "w_metr50", "w_report"]
            for j in ("w_train0", "w_train1", "w_hist50", "w_metr50"):           # behind H1-H3 if they are queued
                assert ("--dependency=afterany:900" in by[j][1]) == bool(hreport), by[j]
            assert "afterok:101:102" in by["w_asap"][1] and "PM2S_TAG=hos" in by["w_asap"][1]
            assert "nl_gq_tpg_p20k_s1+meter_v4_gq_pmhs:tidy,d95,pm,rpm,missing" in by["w_gq"][1] and "--conditions gangqinpu" in by["w_gq"][1]
            assert "afterany:105:106:107" in by["w_report"][1]


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
