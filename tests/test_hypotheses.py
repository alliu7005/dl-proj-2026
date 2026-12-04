"""The H1-H3 arms (pace/hypotheses.sh, train_model.py --sources, scripts/hypotheses_report.py) on toy data,
CPU only: what each arm trains on, all four trained / evaluated / reported end to end, the statistics and
the job graph.

    python -m tests.test_hypotheses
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
from tests.batch_env import batch_env  # noqa: E402

ARMS = ("hyp_clean", "hyp_noise", "hyp_real", "hyp_ctx")


def _segment(rng, dataset, source, split, piece, win):
    """A 4/4 window of 8 quarter notes at 120 bpm, with the bar before it as context."""
    ps = rng.integers(50, 75, 8)
    toks = []
    for b in range(2):
        toks += ["bar"] + (["ts_4/4", "key_0"] if b == 0 else [])
        for k in range(4):
            toks += [f"pos_{k}"] + (["staff_0"] if k == 0 else []) + [f"p_{ps[4 * b + k]}", "d_1"]
    notes = np.array([[p, 0.5 * i, 0.4, 70] for i, p in enumerate(ps)], np.float32)
    prompt = ["bar", "ts_4/4", "key_0", "pos_0", "staff_0", "p_60", "d_1", "pos_2", "p_62", "d_1"] if win else []
    return {"dataset": dataset, "source": source, "split": split, "piece": piece, "composition": piece,
            "performance": f"{piece}/perf.mid", "win": win, "start_pos": 0.0, "s_lo": 8 * win, "s_hi": 8 * win + 8,
            "perf_t0": 4.0 * win, "window_sec": 4.0, "carry_min_sec": 0.1, "bar_start": 2 * win, "n_bars": 2,
            "notes": notes, "pedal": np.zeros((0, 2), np.float32), "tokens": toks, "prompt": prompt,
            **({"maestro_split": "test"} if split.endswith("_transcribed") else {})}


def _toy(tmp: Path, more: dict | None = None):
    """``more``: further splits, name -> [(dataset, source)]."""
    from src.preprocessing.store import segment_sizes, write_split
    from src.preprocessing.vocab import Vocab
    rng = np.random.default_rng(0)
    both = [("asap", "clean"), ("pianocore", "transkun_real")]
    plan = {"train": both, "val": both, "test": both[:1], "test_periscope": both[1:],
            "train_transcribed": [("asap", "transkun_real")], "test_transcribed": [("asap", "transkun_real")], **(more or {})}
    segs = {s: [_segment(rng, d, src, s, f"{s}_{d}_{k}", w) for d, src in kinds for k in range(4) for w in range(3)]
            for s, kinds in plan.items()}
    data = tmp / "data" / "processed"
    data.mkdir(parents=True)
    vocab = Vocab.build([s["tokens"] for s in segs["train"]])
    vocab.save(str(data / "vocab.json"))
    for s, xs in segs.items():
        write_split(data / s, iter(xs), tuple(map(sum, zip(*(segment_sizes(x) for x in xs)))), vocab)
    for d in ("configs", "pace"):
        (tmp / d).symlink_to(ROOT / d)
    (tmp / "scripts").symlink_to(ROOT / "scripts")
    return data


def test_arms_end_to_end():
    """Every arm through pace/hypotheses.sh run: the data it draws from, its flags, its results."""
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        _toy(tmp)
        tiny = "--workers 0 --eval-every 2 --eval-loss-windows 4 --eval-decode-windows 1 --batch-tokens 256 --d-model 32 --enc-layers 1 --dec-layers 1 --warmup 1 --device cpu"
        env = batch_env(OMP_NUM_THREADS="1", STEPS="4", SEEDS="0 1", TRAIN_ARGS=tiny, EVAL_ARGS="--device cpu",
                        PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}")
        for arm in ARMS:
            r = subprocess.run(["bash", "pace/hypotheses.sh", "run", arm], cwd=tmp, env=env, capture_output=True, text=True)
            logs = "".join(p.read_text()[-3000:] for p in (tmp / "outputs" / "hypotheses").glob(f"{arm}_s*.log"))
            assert r.returncode == 0, r.stdout + r.stderr + logs
        cfg = {a: json.loads((tmp / "outputs" / "runs" / f"{a}_s1" / "config.json").read_text()) for a in ARMS}
        # 12 ASAP and 12 PERiScoPe windows in train; the real ASAP transcriptions in none of the arms
        assert [cfg[a]["data"]["windows_drawn_from"] for a in ARMS] == [12, 12, 24, 24]
        assert not any(cfg[a]["data"]["train_transcribed"] for a in ARMS)
        assert [cfg[a]["args"]["no_noise"] for a in ARMS] == [True, False, False, False]
        assert [cfg[a]["args"]["context_noise"] for a in ARMS] == [0.0, 0.0, 0.0, 0.5]
        # nothing else differs between the arms
        free = {"name", "no_noise", "sources", "context_noise"}
        same = [{k: v for k, v in cfg[a]["args"].items() if k not in free} for a in ARMS]
        assert all(s == same[0] for s in same) and all(cfg[a]["total_steps"] == 4 for a in ARMS)
        # a finished arm run again trains nothing
        r = subprocess.run(["bash", "pace/hypotheses.sh", "run", "hyp_real"], cwd=tmp, env=env, capture_output=True, text=True)
        assert r.returncode == 0 and "nothing to train" in (tmp / "outputs/hypotheses/hyp_real_s0.log").read_text()
        r = subprocess.run([sys.executable, "scripts/hypotheses_report.py"], cwd=tmp, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        rep = json.loads((tmp / "outputs" / "hypotheses" / "report.json").read_text())
        assert rep["notes"] == [] and set(rep["tests"]) == {"H1", "H2", "H3"}
        # the report's F1 is the evaluation's
        ev = [json.loads((tmp / "outputs" / "runs" / f"hyp_ctx_s{s}" / "eval_pieces_best.json").read_text())["periscope"]["chained"]
              for s in (0, 1)]
        for row in rep["tests"]["H2"]["rows"]:
            if row["condition"] == "periscope":
                want = np.nanmean([e[f"{row['metric']}_f1"] for e in ev])
                assert abs(row["a"] - want) < 1e-9, (row, want)


def test_long_context_in_a_batch():
    """Chained decoding: a looping model's context can pass the position table. That window must not stop the
    evaluation, and the other windows of its batch must be decoded as they are alone."""
    import torch

    from src.scoreformer import build_model
    torch.manual_seed(0)
    n_vocab, limit, budget = 50, 64, 40
    m = build_model("score2seq", dict(vocab_size=n_vocab, d_model=32, enc_layers=1, dec_layers=1, ff=64, n_heads=2,
                                      dropout=0.0, max_tokens=limit, max_notes=32)).eval()
    notes = torch.randn(1, 6, 8)
    notes[..., 0] = torch.randint(40, 80, (1, 6)).float()
    mask = torch.ones(1, 6, dtype=torch.bool)
    short = torch.randint(5, n_vocab, (4,))
    eos = n_vocab + 1                                     # never produced: every output runs to its budget
    alone = list(m.generate(notes, mask, [short], eos, max_new=budget)[0])
    assert len(alone) == budget
    for n_long in (limit - 4, limit, limit + 30):         # nearly full, full, past the table
        both = m.generate(notes.repeat(2, 1, 1), mask.repeat(2, 1), [short, torch.randint(5, n_vocab, (n_long,))],
                          eos, max_new=budget)
        assert list(both[0]) == alone, (n_long, len(both[0]))
    assert len(m.generate(notes, mask, [torch.randint(5, n_vocab, (limit + 30,))], eos, max_new=budget)[0]) == 16


def test_statistics():
    from scripts.hypotheses_report import compare, verdict, window_counts
    gt = ["bar", "ts_4/4", "pos_0", "p_60", "d_1", "pos_1", "p_62", "d_1"]
    c = window_counts(gt, ["bar", "ts_4/4", "pos_0", "p_60", "d_1", "pos_2", "p_62", "d_1"])
    assert c.tolist() == [[4, 4], [2, 4], [2, 2]]          # both pitches, one onset, the bar line
    rng = np.random.default_rng(1)

    def arm(q, seed):
        r = np.random.default_rng(seed)
        out = {}
        for k in range(40):
            n = int(rng.integers(50, 200))
            out[f"p{k}"] = np.array([[2 * r.binomial(n, q), 2 * n]] * 3, float)
        return out
    low, high = [arm(0.80, s) for s in (0, 1)], [arm(0.90, s) for s in (2, 3)]
    up = compare(high, low, "note")
    assert up["lo"] > 0 and abs(up["diff"] - 0.1) < 0.03 and up["lo"] < up["diff"] < up["hi"]
    assert verdict([up]) == "supported" and verdict([compare(low, high, "note")]) == "contradicted"
    none = compare(low, low, "note")
    assert none["diff"] == 0 and verdict([none]) == "inconclusive" and verdict([up, none]) == "inconclusive"
    assert verdict([{**up, "per_seed": [0.3, -0.1]}]) == "inconclusive"   # the seeds must agree


def test_batch():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        (tmp / "pace").symlink_to(ROOT / "pace")
        files = ["vocab.json"] + [f"{s}/index.npy" for s in ("train", "val", "test", "test_periscope", "test_transcribed")]
        for f in files:
            (tmp / "data/processed" / f).parent.mkdir(parents=True, exist_ok=True)
            (tmp / "data/processed" / f).write_text("x")
        meta = tmp / "data/processed/train/meta.jsonl"
        meta.write_text('{"dataset": "asap"}\n')
        (tmp / "bin").mkdir()
        (tmp / "bin" / "sbatch").write_text('#!/bin/bash\nn=$(( $(cat "$SUBMITS.n" 2>/dev/null || echo 100) + 1 ))\n'
                                            'echo $n > "$SUBMITS.n"\nprintf "%s\\t%s\\n" "$n" "$*" >> "$SUBMITS"\necho $n\n')
        (tmp / "bin" / "squeue").write_text('#!/bin/bash\necho "${QUEUED:-}"\n')
        for f in (tmp / "bin").iterdir():
            f.chmod(0o755)
        env = batch_env(SUBMITS=str(tmp / "jobs.txt"), USER="me", PATH=f"{tmp / 'bin'}:{os.environ['PATH']}")
        r = subprocess.run(["bash", "pace/hypotheses.sh"], cwd=tmp, env=env, capture_output=True, text=True)
        assert r.returncode == 1 and "no PERiScoPe" in r.stdout           # an ASAP-only build would make H3 empty
        meta.write_text('{"dataset": "asap"}\n{"dataset": "pianocore"}\n')
        r = subprocess.run(["bash", "pace/hypotheses.sh"], cwd=tmp, env={**env, "QUEUED": "h_hyp_real"}, capture_output=True, text=True)
        assert r.returncode == 1 and not (tmp / "jobs.txt").exists()      # never two copies at once
        r = subprocess.run(["bash", "pace/hypotheses.sh"], cwd=tmp, env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        rows = [ln.split("\t") for ln in (tmp / "jobs.txt").read_text().splitlines()]
        by = {x[1].split("-J ")[1].split()[0]: x for x in rows}
        assert list(by) == ["hlabels"] + [f"h_{a}" for a in ARMS] + ["hreport"]
        assert "build_metrical.py --splits $s" in by["hlabels"][1]
        for a in ARMS:
            assert "--dependency=afterok:101" in by[f"h_{a}"][1] and f"run {a}" in by[f"h_{a}"][1]
        assert "afterany:102:103:104:105" in by["hreport"][1]


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
