"""Scores that share their music with one of our validation or test pieces, taken out of train_synthetic.pkl.

    python scripts/filter_synthetic.py --synthetic data/processed/pdmx --workers 16

PDMX's scores are by anyone, test pieces included, under any title: compared as scripts/audit_leaks.py does, by runs of
10 onsets. A score goes when it holds FLAG (15%) of a held-out piece's runs, or FLAG of its own runs are in one. The
pickle is rewritten; what was dropped is in <synthetic>/meter/filter_report.json.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.audit_leaks import FLAG, by_piece, collect, fingerprints  # noqa: E402

HELD_OUT = ("val", "val_transcribed", "val_periscope", "val_gangqinpu",
            "test", "test_transcribed", "test_periscope", "test_gangqinpu")


def perf_runs(p: dict) -> set[bytes]:
    """A rendered performance's fingerprints: its notes put back on their place in the score."""
    notes = np.asarray(p["notes"], np.float64)
    q = np.round(np.interp(notes[:, 1], p["gt"]["t"], p["gt"]["q"]) * 12).astype(int)
    inside = (notes[:, 1] >= p["gt"]["t"][0] - 0.05) & (notes[:, 1] < p["gt"]["t"][-1])
    by = defaultdict(set)
    for on, pitch in zip(q[inside], notes[inside, 0].astype(int)):
        by[on].add(int(pitch))
    return fingerprints([sorted(by[o]) for o in sorted(by)])


def leaks(perfs: list, held_out: dict) -> dict:
    """{score: (held-out piece, share of it, share of the score)} of the scores to drop."""
    where = defaultdict(list)
    for piece, v in held_out.items():
        for r in v:
            where[r].append(piece)
    own = defaultdict(set)
    for p in perfs:
        own[p["piece"]] |= perf_runs(p)
    out = {}
    for score, v in own.items():
        for piece, n in Counter(x for r in v for x in where.get(r, ())).most_common(3):
            a, b = n / len(held_out[piece]), n / len(v)
            if a >= FLAG or b >= FLAG:
                out[score] = (piece, round(a, 3), round(b, 3))
                break
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", required=True)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    data, meter = Path(args.data), Path(args.synthetic) / "meter"
    held = {}
    for s in HELD_OUT:
        if (data / s / "index.npy").exists():
            held |= {f"{s}/{p}": v for p, v in by_piece(collect(data, s, args.workers)).items() if len(v) >= 20}
    if not held:
        raise SystemExit(f"no validation or test windows in {data}: nothing to compare with")
    perfs = pickle.load(open(meter / "train_synthetic.pkl", "rb"))
    bad = leaks(perfs, held)
    keep = [p for p in perfs if p["piece"] not in bad]
    tmp = meter / "train_synthetic.tmp"
    pickle.dump(keep, open(tmp, "wb"))
    tmp.replace(meter / "train_synthetic.pkl")
    (meter / "filter_report.json").write_text(json.dumps({"held_out_pieces": len(held), "performances_before": len(perfs),
                                                          "performances_kept": len(keep), "dropped_scores": bad}, indent=1))
    print(f"{len(bad)} scores share music with one of {len(held)} held-out pieces: dropped; {len(keep)} of {len(perfs)} performances kept")


if __name__ == "__main__":
    main()
