"""Round 16, part A: the time-signature prior (src/meter.py ts_logprior, the decoder with it, its
tuning), pace/v2_jobs.sh tsprior, the report and pace/v2_round16.sh.

    python -m tests.test_round16
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_prior_and_decoder():
    """test_meter's: the prior on its own, and the decoder against the plain Viterbi with it on."""
    from tests.test_meter import test_decode_matches_reference, test_ts_prior
    test_ts_prior()
    test_decode_matches_reference()


def _bin(tmp: Path, name: str, body: str):
    (tmp / "bin").mkdir(exist_ok=True)
    f = tmp / "bin" / name
    f.write_text("#!/bin/bash\n" + body)
    f.chmod(0o755)


def test_tsprior_task():
    """<meter>_tsp: the checkpoint linked, the decoder and config copied (an ensemble's spec too), tuned
    with the noise its meter was tuned with (TSP_NOISE first), then PM2S's beats for a PM2S_RUNS meter;
    a meter not tuned is skipped and the task fails."""
    from tests.batch_env import batch_env
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        (tmp / "pace").mkdir()
        shutil.copy(ROOT / "pace" / "v2_jobs.sh", tmp / "pace")
        for m in ("meter_v4_gq_pmhs", "meter_v4_gq_pmhs_ens4"):
            for f in ("decode.json", "eval_meter.json", "config.json"):
                (tmp / "outputs/runs" / m).mkdir(parents=True, exist_ok=True)
                (tmp / "outputs/runs" / m / f).write_text("{}")
        (tmp / "outputs/runs/meter_v4_gq_pmhs/best.pt").write_text("x")
        (tmp / "outputs/runs/meter_v4_gq_pmhs_ens4/ensemble.json").write_text("{}")
        _bin(tmp, "python", 'echo "$*" >> "$CALLS"\n')
        run = lambda *a, **env: subprocess.run(  # noqa: E731
            ["bash", "-c", 'export PATH="$PWD/bin:$PATH"; bash pace/v2_jobs.sh tsprior "$@"', "_", *a], cwd=tmp,
            env=batch_env(CALLS=str(tmp / "calls.txt"), **env), capture_output=True, text=True)
        r = run("meter_v4_gq_pmhs")
        assert r.returncode == 0, r.stdout + r.stderr
        calls = (tmp / "calls.txt").read_text().splitlines()
        assert calls == ["scripts/eval_meter.py --run meter_v4_gq_pmhs_tsp --ts-prior --tune-noise configs/beat_noise_pm2s_hos.json",
                         "scripts/eval_meter.py --run meter_v4_gq_pmhs_tsp --tracker pm2s"], calls
        tp = tmp / "outputs/runs/meter_v4_gq_pmhs_tsp"
        assert (tp / "best.pt").is_symlink() and (tp / "decode.json").exists() and not (tp / "ensemble.json").exists()
        (tmp / "calls.txt").unlink()
        r = run("meter_v4_gq_pmhs_ens4", "meter_v4_gq_nope", TSP_NOISE="configs/n.json")
        assert r.returncode == 1 and "meter_v4_gq_nope: not tuned" in r.stdout, r.stdout + r.stderr
        calls = (tmp / "calls.txt").read_text().splitlines()
        assert calls[0].endswith("--ts-prior --tune-noise configs/n.json") and len(calls) == 2, calls
        te = tmp / "outputs/runs/meter_v4_gq_pmhs_ens4_tsp"
        assert (te / "ensemble.json").exists() and not (te / "best.pt").exists()


def test_report():
    """Empty: a report all the same; with a meter and its _tsp copy: both rows, the difference, the
    prior's weight, the 6/4 performances."""
    from scripts.round16_report import main
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        main(["--runs-dir", str(tmp / "runs"), "--out", str(tmp / "out")])
        assert "Round 16" in (tmp / "out" / "report.md").read_text()
        r = lambda d, ts: {"grid_downbeat_f": d, "grid_ts_acc": ts, "grid_ts_acc_equiv": ts,  # noqa: E731
                           "ts_confusion": [["4/4", "4/4", 9], ["4/4", "12/8", 3]]}
        for run, d, w in (("meter_v4_gq_pmhs", 0.5, None), ("meter_v4_gq_pmhs_tsp", 0.6, 1.0)):
            (tmp / "runs" / run).mkdir(parents=True)
            (tmp / "runs" / run / "eval_meter.json").write_text(json.dumps({"real_pm2s_hos": r(d, d), "real": r(0, 0)}))
            if w is not None:
                (tmp / "runs" / run / "decode.json").write_text(json.dumps({"decode": {"ts_prior_weight": w}}))
        (tmp / "runs/meter_v4_gq_pmhs/meter_scores_real_pm2s_hos.json").write_text(json.dumps(
            [{"performance": "Bach/x", "true_ts": "6/4", "decoded_ts": "6/8", "grid_ts_acc": 0.1, "grid_downbeat_f": 0.4},
             {"performance": "Bach/y", "true_ts": "4/4", "decoded_ts": "4/4", "grid_ts_acc": 1.0, "grid_downbeat_f": 1.0}]))
        main(["--runs-dir", str(tmp / "runs"), "--out", str(tmp / "out")])
        md = (tmp / "out" / "report.md").read_text()
        assert "| `meter_v4_gq_pmhs_tsp` | 1.0 | - | 0.600 / 0.600 / 0.600 |" in md, md
        assert "+0.100 / +0.100" in md and "4/4→12/8 3" in md and "Bach/x | 6/8" in md and "Bach/y" not in md


def test_round16_batch():
    """The tests first, the three prior jobs side by side after them with PM2S's retrained weights and
    the PM2S noise, the report after all three (afterany)."""
    from tests.batch_env import batch_env
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        (tmp / "pace").mkdir()
        shutil.copy(ROOT / "pace" / "v2_round16.sh", tmp / "pace")
        files = ["outputs/runs/pm2s_hos/best.pt", "configs/beat_noise_pm2s_hos.json"]
        files += [f"outputs/runs/{m}/decode.json" for m in ("meter_v4_gq_pmhs", "meter_v4_gq_pmhs_ptr", "meter_v4_gq_pmhs_ptr_s1",
                                                           "meter_v4_gq_pmhs_ptr_s2", "meter_v4_gq_pmhs_ptr_ens3",
                                                           "meter_v4_gq_pmhs_ens4")]
        for f in files:
            (tmp / f).parent.mkdir(parents=True, exist_ok=True)
            (tmp / f).write_text("x")
        _bin(tmp, "sbatch", 'n=$(( $(cat "$SUBMITS.n" 2>/dev/null || echo 100) + 1 ))\n'
                            'echo $n > "$SUBMITS.n"\nprintf "%s\\t%s\\n" "$n" "$*" >> "$SUBMITS"\necho $n\n')
        r = subprocess.run(["bash", "-c", 'export PATH="$PWD/bin:$PATH"; bash pace/v2_round16.sh'], cwd=tmp,
                           env=batch_env(SUBMITS=str(tmp / "jobs.txt"), USER="me"), capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        by = {ln.split("\t")[1].split("-J ")[1].split()[0]: ln.split("\t") for ln in (tmp / "jobs.txt").read_text().splitlines()}
        assert list(by) == ["r6tests", "t6single", "t6seeds", "t6ens", "r6final"]
        for j in ("t6single", "t6seeds", "t6ens"):
            assert f"afterok:{by['r6tests'][0]}" in by[j][1] and "--gres=gpu:1" in by[j][1], j
            assert "PM2S_TAG=hos" in by[j][1] and "pm2s_hos/best.pt" in by[j][1] and "TSP_NOISE=configs/beat_noise_pm2s_hos.json" in by[j][1], j
        assert "tsprior meter_v4_gq_pmhs_ptr_ens3 meter_v4_gq_pmhs_ens4" in by["t6ens"][1]
        ends = ":".join(by[k][0] for k in ("t6single", "t6seeds", "t6ens"))
        assert f"afterany:{ends}" in by["r6final"][1] and "round16_report.py" in by["r6final"][1] and "gpu" not in by["r6final"][1]
        # a meter round 15 did not tune: nothing submitted
        (tmp / "outputs/runs/meter_v4_gq_pmhs_ens4/decode.json").unlink()
        (tmp / "jobs.txt").unlink()
        r = subprocess.run(["bash", "-c", 'export PATH="$PWD/bin:$PATH"; bash pace/v2_round16.sh'], cwd=tmp,
                           env=batch_env(SUBMITS=str(tmp / "jobs.txt"), USER="me"), capture_output=True, text=True)
        assert r.returncode == 1 and "meter_v4_gq_pmhs_ens4/decode.json" in r.stdout and not (tmp / "jobs.txt").exists()


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
