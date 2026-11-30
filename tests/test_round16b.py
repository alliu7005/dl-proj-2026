"""Round 16, part B: the team's release measured again, the candidate against seq2seq
(pace/v2_round16b.sh, scripts/round16b_report.py).

    python -m tests.test_round16b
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

TEAM = "v2_nl_gq_mc_hf_meter_v4_gq_d95_tidy_jf_bd"
NEEDED = ("outputs/runs/pm2s_hos/best.pt", "outputs/runs/nl_gq_mc_hf/best.pt", "outputs/runs/nl_gq_mc_hf/beat_decode.json",
          "outputs/runs/nl_gq/beat_decode.json", "outputs/runs/meter_v4_gq_pmhs_ptr_tsp/eval_meter.json",
          "outputs/system_eval_gangqinpu/manifest.json", "outputs/system_eval/manifest.json", "bd/MIDI2ScoreTF.ckpt")


def _run(tmp: Path):
    from tests.batch_env import batch_env
    return subprocess.run(["bash", "-c", 'export PATH="$PWD/bin:$PATH"; bash pace/v2_round16b.sh'], cwd=tmp,
                          env=batch_env(SUBMITS=str(tmp / "jobs.txt"), USER="me", BD=str(tmp / "bd")),
                          capture_output=True, text=True)


def test_round16b_batch():
    """t5debug's clean scores moved in (paths rewritten), once; the tests first; T, B and P each its own
    2 h GPU job under timeout with faulthandler, the PM2S jobs with PM2S's retrained weights; the
    scoring and report after all four (afterany); a missing input submits nothing."""
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        (tmp / "pace").mkdir()
        shutil.copy(ROOT / "pace" / "v2_round16b.sh", tmp / "pace")
        for f in NEEDED:
            (tmp / f).parent.mkdir(parents=True, exist_ok=True)
            (tmp / f).write_text("x")
        dbg = tmp / "outputs/t5debug" / TEAM
        (dbg / "clean").mkdir(parents=True)
        (dbg / "clean" / "a.musicxml").write_text("<x/>")
        (dbg / "summary.json").write_text(json.dumps({"pieces": [{"musicxml": f"outputs/t5debug/{TEAM}/clean/a.musicxml"}]}))
        (tmp / "bin").mkdir()
        sb = tmp / "bin" / "sbatch"
        sb.write_text('#!/bin/bash\nn=$(( $(cat "$SUBMITS.n" 2>/dev/null || echo 100) + 1 ))\n'
                      'echo $n > "$SUBMITS.n"\nprintf "%s\\t%s\\n" "$n" "$*" >> "$SUBMITS"\necho $n\n')
        sb.chmod(0o755)
        r = _run(tmp)
        assert r.returncode == 0, r.stdout + r.stderr
        moved = tmp / "outputs/system_eval" / TEAM
        assert (moved / "clean" / "a.musicxml").exists() and not (moved / "summary.json.bak").exists()
        assert json.loads((moved / "summary.json").read_text())["pieces"][0]["musicxml"] == f"outputs/system_eval/{TEAM}/clean/a.musicxml"
        by = {ln.split("\t")[1].split("-J ")[1].split()[0]: ln.split("\t") for ln in (tmp / "jobs.txt").read_text().splitlines()}
        assert list(by) == ["r6btests", "t6basap", "t6bgq", "b6bgq", "p6basap", "r6bfinal"], list(by)
        assert "tests.test_round16b" in by["r6btests"][1]
        for j in ("t6basap", "t6bgq", "b6bgq", "p6basap"):
            assert f"afterok:{by['r6btests'][0]}" in by[j][1] and "--gres=gpu:1" in by[j][1] and "-t 2:00:00" in by[j][1], j
            assert "PYTHONFAULTHANDLER=1" in by[j][1] and "timeout -s ABRT 6600" in by[j][1], j
        assert "nl_gq_mc_hf+meter_v4_gq" in by["t6basap"][1] and "--manifest" not in by["t6basap"][1]
        assert "nl_gq_mc_hf+meter_v4_gq" in by["t6bgq"][1] and "system_eval_gangqinpu/manifest.json" in by["t6bgq"][1]
        assert "PM2S_TAG" not in by["t6basap"][1] and "PM2S_TAG" not in by["t6bgq"][1]
        assert "nl_gq+meter_v4_gq_pmhs " in by["b6bgq"][1] and "--real-beats pm2s" in by["b6bgq"][1] and "PM2S_TAG=hos" in by["b6bgq"][1]
        assert "systems nl_gq+meter_v4_gq_pmhs_ptr_tsp:tidy,d95,jf,pm,rpm,missing" in by["p6basap"][1]
        assert "PUBLISH=0" in by["p6basap"][1] and "PM2S_TAG=hos" in by["p6basap"][1]
        ends = ":".join(by[k][0] for k in ("t6basap", "t6bgq", "b6bgq", "p6basap"))
        assert f"afterany:{ends}" in by["r6bfinal"][1] and "round16b_report.py" in by["r6bfinal"][1]
        assert "gpu" not in by["r6bfinal"][1] and "bd311" in by["r6bfinal"][1]
        # a second launch leaves the moved scores alone
        (moved / "summary.json").write_text("kept")
        (tmp / "jobs.txt").unlink()
        assert _run(tmp).returncode == 0 and (moved / "summary.json").read_text() == "kept"
        # an input missing: nothing submitted
        (tmp / "outputs/runs/meter_v4_gq_pmhs_ptr_tsp/eval_meter.json").unlink()
        (tmp / "jobs.txt").unlink()
        r = _run(tmp)
        assert r.returncode == 1 and "meter_v4_gq_pmhs_ptr_tsp/eval_meter.json" in r.stdout and not (tmp / "jobs.txt").exists()


def test_report():
    """No results: a report all the same, every pair not measured; with results: the means per condition."""
    from scripts import round16b_report as rep
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        rep.main(["--asap", str(tmp / "none.json"), "--gq", str(tmp / "none.json"), "--out", str(tmp / "out")])
        md = (tmp / "out" / "report.md").read_text()
        assert "Round 16b" in md and f"| `{rep.CBD}` | `{rep.TEAM}` |" in md and "not measured" in md
        assert f"| `{rep.CBD}` | `{rep.SEQ_PM}` |" in md and f"| `{rep.TSP}` | `{rep.C}` |" in md
    res = {"asap": {(rep.TEAM, "real"): {"p1": 12.0, "p2": 13.0}, (rep.CBD, "real"): {"p1": 10.0, "p2": 10.5}}, "gq": {}}
    rows = rep.mean_rows(res)
    assert any(r.startswith("| the team's release |") and "12.50 (2)" in r for r in rows), rows
    assert any(r.startswith("| the candidate + beat decoding |") and "10.25 (2)" in r for r in rows), rows
    assert not any("seq2seq" in r for r in rows), rows


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
