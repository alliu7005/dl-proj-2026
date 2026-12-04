"""NoteBeats: the decoder, training end to end, the checkpoint in PM2SBeats, pop rhythms, the leak filter, report and batch.

    python -m tests.test_note_beats
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import note_beats_report, train_note_beats  # noqa: E402
from scripts.train_pm2s import example  # noqa: E402
from src.beats import f_measure  # noqa: E402
from src.note_beats import DECODER, IBI_BINS, bar_lines, decode, ibi_class  # noqa: E402
from tests.batch_env import batch_env  # noqa: E402
from tests.test_pm2s_train import make_perf, pm2s_env  # noqa: E402


def outputs_for(onsets, beats, downs, conf=3.0):
    """What a sure model would say."""
    b, d, k = train_note_beats.targets(onsets, beats, downs)
    tempo = np.full((len(onsets), IBI_BINS), -8.0)
    tempo[np.arange(len(onsets)), np.clip(np.rint(k).astype(int), 0, IBI_BINS - 1)] = -0.05
    return (2 * b - 1) * conf, (2 * d - 1) * conf, tempo


def test_decode():
    beats = 1 + 0.5 * np.arange(48)
    onsets = np.sort(np.concatenate([beats, beats[:-1] + 0.25]))
    bt, bd = decode(*outputs_for(onsets, beats, beats[::4]), onsets)
    assert np.allclose(bt, beats) and bd.tolist() == [i % 4 == 0 for i in range(48)]
    gone = ~np.isin(np.round(onsets, 3), np.round(beats[[5, 13, 14, 15, 30]], 3))     # beats without a note
    bt, bd = decode(*(x[gone] for x in outputs_for(onsets, beats, beats[::4])), onsets[gone])
    assert len(bt) == 48 and np.allclose(bt, beats, atol=1e-6) and bd.tolist() == [i % 4 == 0 for i in range(48)]
    two = np.concatenate([beats, beats + 60])                                        # a long pause: both halves kept
    bt, _ = decode(*outputs_for(two, two, two[::4]), two)
    assert f_measure(two, bt) > 0.99
    t, d = decode(np.zeros(1), np.zeros(1), np.zeros((1, IBI_BINS)), np.zeros(1))
    assert len(t) == len(d) == 0


def test_bar_lines():
    three = np.where(np.arange(30) % 3 == 1, 2.0, -2.0)                              # a pickup beat, then 3/4
    assert np.nonzero(bar_lines(three, 4.0))[0].tolist() == list(range(1, 30, 3))
    three[7] = -0.5                                                                  # one unsure bar line is kept
    assert bar_lines(three, 4.0)[7]
    mix = np.full(40, -3.0)
    mix[[*range(0, 20, 4), *range(20, 40, 3)]] = 3.0                                 # 4/4, then 3/4
    assert np.nonzero(bar_lines(mix, 4.0))[0].tolist() == [*range(0, 20, 4), *range(20, 40, 3)]


def test_pop_rhythms():
    ex = example(make_perf("a"))
    rng = np.random.default_rng(0)
    for f in (train_note_beats.swing, train_note_beats.anticipate):
        for _ in range(20):
            a = f(ex, rng)
            assert len(a["notes"]) == len(ex["notes"]) and np.array_equal(a["t"], ex["t"])
            assert np.all(np.diff(a["notes"][:, 1]) >= 0) and np.all(a["notes"][:, 2] > a["notes"][:, 1])
    sw = train_note_beats.swing({**ex, "notes": np.array([[60, 1.0, 1.2, 60], [60, 1.25, 1.4, 60], [60, 1.5, 1.6, 60]], np.float32)},
                                np.random.default_rng(1))["notes"]
    assert abs(sw[0, 1] - 1.0) < 1e-6 and 1.25 <= sw[1, 1] < 1.35 and abs(sw[2, 1] - 1.5) < 1e-6


def write(data: Path):
    m = data / "meter"
    m.mkdir(parents=True)
    for split, n in (("train", 2), ("val", 2), ("test", 2), ("train_gangqinpu", 3), ("val_gangqinpu", 2), ("test_gangqinpu", 2),
                     ("train_synthetic", 2)):
        perfs = [{**make_perf(f"{split}/{i}", ibi=0.45 + 0.05 * i, seed=i), "genre": ("pop", "classical")[i % 2]} for i in range(n)]
        pickle.dump(perfs, open(m / f"{split}.pkl", "wb"))


def test_train_load_report():
    import torch

    from src.pm2s_beats import PM2SBeats, build_model
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        write(tmp / "data")
        runs = tmp / "runs"
        base = ["--data", str(tmp / "data"), "--runs-dir", str(runs), "--device", "cpu", "--batch-size", "2", "--length", "64",
                "--min-length", "32", "--dim", "32", "--layers", "1", "--eval-every", "2", "--normal-priority", "--warmup", "1"]
        train_note_beats.main(base + ["--name", "a", "--steps", "2", "--pop", "--synthetic", "0.25"])
        cfg = json.loads((runs / "a" / "config.json").read_text())
        assert abs(cfg["data"]["sample_share"]["synthetic"] - 0.25) < 1e-9 and abs(sum(cfg["data"]["sample_share"].values()) - 1) < 1e-9
        assert cfg["data"]["gangqinpu_pop"] == 2
        train_note_beats.main(base + ["--name", "a", "--steps", "4", "--pop", "--synthetic", "0.25", "--resume"])
        st = json.loads((runs / "a" / "status.json").read_text())
        assert st["phase"] == "done" and st["step"] == 4 and len((runs / "a" / "log.csv").read_text().splitlines()) == 3
        with pm2s_env(str(runs / "a" / "best.pt"), "nba"):                           # through the variables every job uses
            tr = PM2SBeats()
        notes = make_perf("c")["notes"]
        assert tr.decoder == DECODER
        bt, bd = tr(notes)
        assert len(bt) == len(bd) and bd.dtype == bool
        b, d, on = tr.probabilities(notes)
        assert len(b) == len(d) == len(on) == len(notes) and 0 <= b.min() and b.max() <= 1
        (runs / "pm2s_hos").mkdir()
        torch.save(build_model().state_dict(), runs / "pm2s_hos" / "best.pt")
        note_beats_report.main(["beats", "--runs", "a", "not_there", "--data", str(tmp / "data"), "--runs-dir", str(runs), "--out", str(tmp / "out")])
        text = (tmp / "out" / "beats.md").read_text()
        assert (tmp / "out" / "pick").read_text() == "a\n" and "left out: not_there" in text and "pop recordings only (Gangqinpu): 1 perf" in text
        assert PM2SBeats(runs / "a" / "best.pt").decoder["kind"] in ("search", "pm2s")


def test_long_piece():
    """More notes than a window: every note gets an output."""
    from src.note_beats import NoteBeats, outputs
    n = 2500
    seq = np.stack([np.full(n, 60), np.arange(n) * 0.1, np.full(n, 0.1), np.full(n, 64)], 1)
    b, d, t = outputs(NoteBeats(32, 1, 8).eval(), seq)
    assert len(b) == len(d) == len(t) == n and np.isfinite(b).all() and np.isfinite(t).all()
    assert abs(ibi_class(0.15)) < 1e-9 and abs(ibi_class(4.0) - (IBI_BINS - 1)) < 1e-9


def test_filter():
    """The same music is found whatever its timing and key; other music is not."""
    from scripts.audit_leaks import fingerprints
    from scripts.filter_synthetic import leaks

    def perf(name, seed, shift=0, timing=0):
        r, w = np.random.default_rng(seed), np.random.default_rng(timing)
        q = np.arange(0, 64, 0.5)
        p = r.integers(48, 80, len(q))
        t = 0.6 * q + w.normal(0, 0.01, len(q))
        notes = np.stack([p + shift, t, t + 0.2, np.full(len(q), 60)], 1)
        return {"piece": name, "notes": notes, "gt": {"t": 0.6 * np.arange(65), "q": np.arange(65.0)}}, {float(Fraction(x)): [int(y)] for x, y in zip(q, p)}
    same, score = perf("x", 1, shift=3, timing=5)
    other, _ = perf("y", 2)
    held = {"test/piece": fingerprints([score[k] for k in sorted(score)])}
    assert list(leaks([same, other], held)) == ["x"]


def test_batch():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        (tmp / "pace").symlink_to(ROOT / "pace")
        for f in ("bd/MIDI2ScoreTF.ckpt", "outputs/runs/pm2s_hos/best.pt", "outputs/runs/meter_v4_gq_pmhs/best.pt", "outputs/runs/nl_gq/best.pt",
                  *(f"data/processed/meter/{x}.pkl" for x in ("train", "train_periscope", "train_gangqinpu", "val_gangqinpu", "test_gangqinpu")),
                  "outputs/system_eval/manifest.json", "outputs/system_eval_gangqinpu/manifest.json"):
            (tmp / f).parent.mkdir(parents=True, exist_ok=True)
            (tmp / f).write_text("x")
        (tmp / "bin").mkdir()
        (tmp / "bin" / "sbatch").write_text('#!/bin/bash\nn=$(( $(cat "$SUBMITS.n" 2>/dev/null || echo 100) + 1 ))\n'
                                            'echo $n > "$SUBMITS.n"\nprintf "%s\\t%s\\n" "$n" "$*" >> "$SUBMITS"\necho $n\n')
        (tmp / "bin" / "squeue").write_text('#!/bin/bash\necho "$QUEUED"\n')
        for f in (tmp / "bin").iterdir():
            f.chmod(0o755)

        def run(name, queued="w_report", ok=True):
            jobs = tmp / name
            r = subprocess.run(["bash", "pace/note_beats.sh"], cwd=tmp, capture_output=True, text=True,
                               env=batch_env(SUBMITS=str(jobs), USER="me", BD=str(tmp / "bd"), QUEUED=queued, PATH=f"{tmp / 'bin'}:{os.environ['PATH']}"))
            assert (r.returncode == 0) == ok, r.stdout + r.stderr
            by = {ln.split("-J ")[1].split()[0]: ln for ln in jobs.read_text().splitlines()} if jobs.exists() else {}
            for ln in by.values():                                                  # what each job runs is valid bash
                assert subprocess.run(["bash", "-n", "-c", ln.split("--wrap=", 1)[1]], capture_output=True).returncode == 0, ln
            return by, r.stdout
        by, out = run("no_scores")
        assert list(by) == ["n_tests", "n_base", "n_pop", "n_beats", "n_asap", "n_gq", "n_score", "n_report"] and "nb_syn skipped" in out
        assert "afterany:102:103" in by["n_beats"] and "--runs nb_base nb_base_s1 nb_pop nb_pop_s1 --workers" in by["n_beats"]
        assert "--name nb_pop_s1 --resume --max-hours 3.5 --workers 10 --normal-priority --pop --seed 1" in by["n_pop"]
        assert "PM2S_TAG=${run//_/}" in by["n_gq"] and "afterok:104" in by["n_gq"] and "gangqinpu_real" in by["n_gq"]
        (tmp / "data/raw/pdmx/mxl").mkdir(parents=True)
        (tmp / "data/raw/pdmx/mxl/a.mxl").write_text("x")
        by, _ = run("scores")
        assert "afterok:104" in by["n_syn"] and "filter_synthetic.py" in by["n_synth"] and "afterany:102:103:105" in by["n_beats"]
        assert "nb_syn --workers" in by["n_beats"]
        _, out = run("again", queued="n_pop", ok=False)
        assert "queued or running already" in out


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}", flush=True)
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
