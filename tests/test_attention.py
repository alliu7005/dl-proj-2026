"""The attention experiments around the model (tests/test_scoreformer.py has the model): every arm trained and decoded on toy
data, what differs between the arms, resuming, the validation inputs, the report's decisions and the job graph.

    python -m tests.test_attention
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import attention_report as R  # noqa: E402
from tests.batch_env import batch_env  # noqa: E402
from tests.test_hypotheses import _toy  # noqa: E402

FLAGS = {"a0": (), "a1": ("pitch_bias",), "a2": ("beat_rope",), "a3": ("alignment_bias",), "a4": ("pitch_bias", "beat_rope", "alignment_bias"),
         "a5": ("beat_rope", "beat_fill"), "a6": ("pitch_bias", "beat_rope", "beat_fill", "alignment_bias")}
SWITCHES = ("pitch_bias", "beat_rope", "beat_fill", "alignment_bias")


def toy(tmp: Path) -> Path:
    from src.beats import beats_path, save_beats
    data = _toy(tmp, {"val_transcribed": [("asap", "transkun_real")]})
    for split in ("train", "val", "train_transcribed", "val_transcribed"):
        perfs = {json.loads(x)["performance"] for x in open(data / split / "meta.jsonl")}
        t = 0.5 * np.arange(24)                               # 12 s at 120 bpm
        beats = {p: (t, np.arange(24) % 4 == 0) for p in perfs}
        save_beats(beats_path(data / split, "gt"), beats)
        if split.endswith("_transcribed"):
            beats[sorted(beats)[0]] = (t[:2], np.zeros(2, bool))   # a tracker that gave up: notes without a position
            save_beats(beats_path(data / split, "tracked"), beats)
    return data


def run_arm(tmp, arm, steps="4", extra="", ok=True):
    tiny = "--workers 0 --eval-every 2 --eval-loss-windows 4 --eval-decode-windows 1 --batch-tokens 256 --size small --d-model 64 --enc-layers 1 --dec-layers 1 --warmup 1 --device cpu "
    env = batch_env(OMP_NUM_THREADS="1", STEPS=steps, TRAIN_ARGS=tiny + extra, EVAL_ARGS="--device cpu", SKIP_PIECES="1",
                    PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}")
    r = subprocess.run(["bash", "pace/attention.sh", "run", arm, "0"], cwd=tmp, env=env, capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout + r.stderr


def test_arms_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        data = toy(tmp)
        cfg, runs = {}, tmp / "outputs" / "runs"
        for arm in FLAGS:
            run_arm(tmp, arm)
            cfg[arm] = json.loads((runs / f"att_{arm}" / "config.json").read_text())
            st = json.loads((runs / f"att_{arm}" / "status.json").read_text())
            assert st["phase"] == "done" and st["step"] == 4 and st["notes_per_s"] > 0
            assert ("windows_without_beat_positions" in st) == ("beat_rope" in FLAGS[arm])
            ev = json.loads((runs / f"att_{arm}" / "eval_pieces_best.json").read_text())
            assert set(ev) == {"val_real"} and set(ev["val_real"]) == {"oracle", "chained", "guarded", "meter"}
        same = [{k: v for k, v in c["args"].items() if k not in ("name", *SWITCHES)} for c in cfg.values()]
        assert all(s == same[0] for s in same)                                   # the arms differ in the switches only
        ref = json.loads((ROOT / "outputs/runs/sf_base_reg_cab_c128/config.json").read_text())["args"] if \
            (ROOT / "outputs/runs/sf_base_reg_cab_c128/config.json").exists() else {}
        for k in ("dropout", "weight_decay", "lr", "context_before", "context_after", "aux_metrical", "aux_weight", "beats", "beat_noise",
                  "beat_dropout", "transcribed_beats", "label_smoothing", "ornament_weight", "context_noise", "batch_notes", "grad_accum"):
            assert not ref or same[0][k] == ref[k], (k, same[0][k], ref[k])       # the reference's recipe
        for arm, on in FLAGS.items():
            m = cfg[arm]["model"]
            assert {k for k in SWITCHES if m.get(k)} == set(on) and m["n_features"] == 17
        assert cfg["a0"]["params"] == cfg["a2"]["params"] < cfg["a1"]["params"]
        # a finished run again: nothing trained; an interrupted one resumes with its switches; a switch it lacks is refused
        status = runs / "att_a4" / "status.json"
        before = json.loads(status.read_text())
        assert "nothing to train" in run_arm(tmp, "a4")
        assert json.loads(status.read_text()) == before                          # its speed and memory are still there
        assert "nothing to train" in run_arm(tmp, "a1", extra="--pitch-bias")
        assert "started without --beat-fill" in run_arm(tmp, "a2", extra="--beat-fill", ok=False)
        assert "started without --beat-rope" in run_arm(tmp, "a1", extra="--beat-rope", ok=False)
        for bad, msg in (("--beat-rope", "needs --beats"), ("--beats --beat-fill", "needs --beat-rope"),
                         ("--arch score2seq --beats --pitch-bias", "are for --arch scoreformer")):
            r = subprocess.run([sys.executable, "scripts/train_model.py", "--name", "bad", "--device", "cpu", "--normal-priority", *bad.split()],
                               cwd=tmp, capture_output=True, text=True)
            assert r.returncode and msg in r.stderr, r.stderr[-800:]
        # the same notes and beats for every arm; a window's positions are there or it falls back as a whole
        from src.dataset import ScoreSegmentDataset
        kw = dict(beats="tracked", context_before=8, context_after=4)
        a = ScoreSegmentDataset(str(data / "val_transcribed"), str(data / "vocab.json"), **kw)
        b = ScoreSegmentDataset(str(data / "val_transcribed"), str(data / "vocab.json"), beat_positions=True, **kw)
        share = [float((b[i]["notes"][:, -1] > 0.5).float().mean()) for i in range(len(b))]
        assert all(a[i]["notes"].equal(b[i]["notes"][:, :-2]) for i in range(len(a))) and 1.0 in share and 0.0 in share
        # the report reads what the runs wrote (no whole pieces here)
        r = subprocess.run([sys.executable, "scripts/attention_report.py"], cwd=tmp, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert "| a4 | meter |" in r.stdout and "| a6 | meter |" in r.stdout and "alignment bias of a3 learned" in r.stdout and "By chords" in r.stdout and "Nothing yet" in r.stdout


def fake_results(root: Path, errors: dict, conds=("real", "clean"), missing=()):
    """errors: {(arm, seed): mean error}; ten compositions of two performances, a little noise of their own."""
    root.mkdir(parents=True, exist_ok=True)
    perfs = [f"C/p{i}/x{k}.mid" for i in range(10) for k in range(2)]
    (root / "manifest.json").write_text(json.dumps([{"condition": c, "performance": p, "reference": str(root / "ref.musicxml")} for c in conds for p in perfs]))
    (root / "ref.musicxml").write_text('<part id="P1"><beats>4</beats><beat-type>4</beat-type></part>')
    rows = []
    for (arm, seed), err in errors.items():
        s = R.run_name(arm, seed) + "_meter_sb"
        rng = np.random.default_rng([seed, *arm.encode()])
        for c in conds:
            for i, p in enumerate(perfs):
                e = None if (arm, seed, c, i) in missing else err + i // 2 + rng.normal(0, 0.1)
                rows.append({"system": s, "condition": c, "performance": p, "muster": {"MeanER": e, "PitchER": 1.0} if e is not None else None})
        (root / s).mkdir(exist_ok=True)
        (root / s / "s.musicxml").write_text('<part id="P1">' + "".join(f"<beats>{b}</beats><beat-type>4</beat-type>" for b in (4, 4, 3, 4)) + '</part><part id="P2"></part>')
        (root / s / "summary.json").write_text(json.dumps({"pieces": [
            {"condition": c, "performance": p, "windows": 50, "guard_fallbacks": 2, "meter_fixes": 1, "seconds": 3.0, "musicxml": str(root / s / "s.musicxml")}
            for c in conds for p in perfs]}))
    (root / "results.json").write_text(json.dumps({"pieces": rows}))


def test_report_decisions():
    old = Path.cwd()
    one = {"a0": 10.0, "a1": 10.5, "a2": 7.0, "a3": 9.5, "a4": 7.5, "a5": 9.0, "a6": 8.0}   # a2 and a4 are reported, not chosen
    with tempfile.TemporaryDirectory() as t:
        try:
            os.chdir(t)
            fake_results(R.VAL, {(a, 0): e for a, e in one.items() if a != "a3"})
            R.main([])
            assert not (R.OUT / "best_single_fill").exists()                           # an arm is missing: nothing frozen
            fake_results(R.VAL, {(a, 0): e for a, e in one.items()}, missing={("a1", 0, "real", 3)})
            R.main([])
            text = (R.OUT / "report.md").read_text()
            assert (R.OUT / "best_single_fill").read_text() == "a5\n" and not (R.OUT / "choice").exists() and "Provisional" in text
            assert "1 real, 0 clean" in text                                       # a1's failed piece, as 100
            assert R.Scores(R.VAL).errors("a1", 0, "real")["C/p1/x1.mid"] == 100.0
            d = R.decoding(R.Scores(R.VAL), "a0", 0, "real")
            assert (d["fallbacks"], d["fixes"], d["changes"], d["seconds"]) == (4.0, 2.0, 2.0, 3.0)
            three = {(a, s): e + 0.1 * s for a, e in one.items() for s in (R.SEEDS if a in ("a0", "a5", "a6") else (0,))}
            fake_results(R.VAL, three)
            R.main([])
            assert (R.OUT / "choice").read_text() == "a6\n"
            assert R.decide(R.Scores(R.VAL), "a5")[0] == "a6"
            fake_results(R.VAL, {k: 9.0 if k[0] != "a0" else 10.0 for k in three})    # a6 no better than a5: the simpler one
            assert R.decide(R.Scores(R.VAL), "a5")[0] == "a5"
            fake_results(R.VAL, {k: 10.0 for k in three})                             # nothing better: the control
            assert R.decide(R.Scores(R.VAL), "a5")[0] == "a0"
            R.main([])
            assert (R.OUT / "choice").read_text() == "a6\n"                          # frozen
            fake_results(Path("outputs/system_eval"), {k: v for k, v in three.items() if k[0] in ("a0", "a6")})
            R.main(["--test"])
            assert "| real | 20 | 3 |" in (R.OUT / "test.md").read_text()
        finally:
            os.chdir(old)


def test_validation_inputs():
    """--split val: the ASAP pieces of the validation split, never PERiScoPe's; the test set's folder is refused."""
    import csv

    from scripts import system_inputs
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        data = toy(tmp)
        perfs = {s: sorted({json.loads(x)["performance"] for x in open(data / s / "meta.jsonl") if json.loads(x)["dataset"] == "asap"}) for s in ("val", "test")}
        with open(tmp / "metadata.csv", "w", newline="") as f:
            w = csv.DictWriter(f, ["midi_performance", "xml_score", "maestro_midi_performance"])
            w.writeheader()
            w.writerows({"midi_performance": p, "xml_score": "x.musicxml", "maestro_midi_performance": ""} for ps in perfs.values() for p in ps)
        for split in ("val", "test"):
            got = system_inputs.build(data, tmp, tmp, tmp, tmp / "out", split)
            assert [e["performance"] for e in got] == perfs[split] and len(got) == 4
        try:
            (tmp / "c.yaml").write_text("{}")
            system_inputs.main(["--split", "val", "--config", str(tmp / "c.yaml")])
        except SystemExit as e:
            assert "another --out" in str(e)
        else:
            raise AssertionError("the validation inputs were written over the test set's")


def test_batch():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        (tmp / "pace").symlink_to(ROOT / "pace")
        files = ["bd/MIDI2ScoreTF.ckpt", "configs/beat_noise.json", "data/processed/val_transcribed/report.json",
                 "outputs/system_eval/manifest.json", "outputs/system_eval_gangqinpu/manifest.json"]
        files += [f"data/processed/{s}/{f}" for s in ("train", "val") for f in ("index.npy", "beats_gt.npz")]
        files += [f"data/processed/{s}/{f}" for s in ("train_transcribed", "val_transcribed") for f in ("index.npy", "beats_tracked.npz")]
        for f in files:
            (tmp / f).parent.mkdir(parents=True, exist_ok=True)
            (tmp / f).write_text("x")
        (tmp / "bin").mkdir()
        (tmp / "bin" / "sbatch").write_text('#!/bin/bash\nn=$(( $(cat "$SUBMITS.n" 2>/dev/null || echo 100) + 1 ))\n'
                                            'echo $n > "$SUBMITS.n"\nprintf "%s\\t%s\\n" "$n" "$*" >> "$SUBMITS"\necho $n\n')
        (tmp / "bin" / "squeue").write_text('#!/bin/bash\necho "$QUEUED"\n')
        for f in (tmp / "bin").iterdir():
            f.chmod(0o755)

        def batch(stage, queued="n_base", ok=True):
            jobs = tmp / f"jobs_{stage}_{queued}"
            r = subprocess.run(["bash", "pace/attention.sh", *([stage] if stage else [])], cwd=tmp, capture_output=True, text=True,
                               env=batch_env(SUBMITS=str(jobs), USER="me", BD=str(tmp / "bd"), QUEUED=queued, PATH=f"{tmp / 'bin'}:{os.environ['PATH']}"))
            assert (r.returncode == 0) == ok, r.stdout + r.stderr
            by = {ln.split("-J ")[1].split()[0]: ln for ln in jobs.read_text().splitlines()} if jobs.exists() else {}
            for ln in by.values():
                assert subprocess.run(["bash", "-n", "-c", ln.split("--wrap=", 1)[1]], capture_output=True).returncode == 0, ln
            return by, r.stdout + r.stderr
        by, _ = batch("")
        assert list(by) == ["a_prep", *(f"a_a{k}_s0{x}" for k in range(5) for x in ("", "b")), "a_score", "a_report"]
        assert all("afterok:101" in by[f"a_a{k}_s0"] and f"attention.sh run a{k} 0" in by[f"a_a{k}_s0b"] for k in range(5))
        assert "afterany:102" in by["a_a0_s0b"] and "afterany:103:105:107:109:111" in by["a_score"] and "--split val" in by["a_prep"]
        assert "system_eval_val" in by["a_score"] and "outputs/system_eval/" not in by["a_score"]        # nothing on the test set
        assert "best_single_fill" in batch("seeds", ok=False)[1] and "choice" in batch("test", ok=False)[1]
        # the repaired arms: while the first stage's last jobs are queued, and scored after them
        by, _ = batch("fill")
        assert list(by) == ["a_prep", "a_a5_s0", "a_a5_s0b", "a_a6_s0", "a_a6_s0b", "a_score", "a_report"]
        assert "afterok:101" in by["a_a6_s0"] and "afterany:103:105 " in by["a_score"] and by["a_prep"].split("--wrap=")[1].count("--split val") == 1
        by, _ = batch("fill", queued="w_x 7\na_a3_s0b 91\na_score 92\na_report 93")
        assert "afterany:103:105:91:92:93 " in by["a_score"]
        assert "queued or running already" in batch("fill", queued="a_a5_s0 94", ok=False)[1]
        (tmp / "outputs/attention/best_single_fill").write_text("a5\n")
        by, _ = batch("seeds")
        assert [j for j in by if not j.endswith("b")] == [f"a_{a}_s{s}" for a in ("a0", "a5", "a6") for s in (1, 2)] + ["a_score", "a_report"]
        assert "--dependency" not in by["a_a0_s1"] and len(by) == 14
        (tmp / "outputs/attention/choice").write_text("a4\n")
        by, _ = batch("test")
        assert list(by) == ["a_test", "a_score", "a_report"] and "--test" in by["a_report"]
        assert "pieces att_a0 att_a0_s1 att_a0_s2 att_a4 att_a4_s1 att_a4_s2" in by["a_test"]
        (tmp / "outputs/attention/choice").write_text("a0\n")
        by, _ = batch("test", queued="y_score")
        assert by["a_test"].endswith("pieces att_a0 att_a0_s1 att_a0_s2")
        assert "queued or running already" in batch("", queued="a_a3_s0b", ok=False)[1]
        assert "screen (default)" in batch("x", ok=False)[1]


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}", flush=True)
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
