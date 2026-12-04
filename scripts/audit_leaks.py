"""Is a test piece in the training data under another name? Compares the written music itself, not the titles.

    python scripts/audit_leaks.py --workers 16          # -> outputs/audit/leaks.md, leaks.json (CPU, some minutes)

The splits are by composition, but a composition is known by its name, and names are matched across ASAP, PianoCoRe
and Gangqinpu. Here every piece is its score tokens' runs of ``N`` consecutive onsets (all pitches struck at each),
relative to the run's lowest first pitch, so a transposition is the same run; runs with few different pitches (scales,
trills, repeated chords) are left out. For every test piece, the share of its runs found in each training piece:
the same work shares most of them, unrelated works almost none. The report prints both as measured on this data
(two performances of one test work; a test work against the other test works) next to the pairs found, so the
threshold can be judged.

Checked: test (Beyer & Dai's 14 ASAP pieces), test_transcribed, test_periscope, test_gangqinpu, against train,
train_transcribed and train_gangqinpu, and val against train. Splits that are not there are skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import blake2b
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval.metrics import flatten  # noqa: E402
from src.preprocessing.store import SegmentStore  # noqa: E402
from src.preprocessing.vocab import Vocab  # noqa: E402

N = 10              # onsets in a run
MIN_PITCHES = 6     # different pitches a run needs
TESTS = ("test", "test_transcribed", "test_periscope", "test_gangqinpu")
TRAINS = ("train", "train_transcribed", "train_gangqinpu")
FLAG = 0.15         # a pair sharing this much of the test piece is listed


def runs(tokens: list[str]) -> set[bytes]:
    """The fingerprints of a window's target."""
    by = defaultdict(set)
    for on, pitch, _, _, grace, tie, *_ in flatten(tokens)[0]:
        if not grace and not tie:
            by[on].add(pitch)
    return fingerprints([sorted(by[o]) for o in sorted(by)])


def fingerprints(chords: list) -> set[bytes]:
    """Of the pitches struck at each onset, in order."""
    out = set()
    for k in range(len(chords) - N + 1):
        run = chords[k:k + N]
        if len({p for c in run for p in c}) >= MIN_PITCHES:
            base = run[0][0]
            out.add(blake2b(b"|".join(bytes((p - base + 128) & 255 for p in c) for c in run), digest_size=8).digest())
    return out


def piece(m: dict) -> str:
    return m.get("composition") or m["piece"]


def _chunk(job):
    split, vocab, idx, wanted = job
    store, v = SegmentStore(split), Vocab.load(vocab)
    out = defaultdict(set)
    for i in idx:
        m = store.meta[i]
        r = runs(v.decode(store.get(i)[2].tolist()))
        out[(piece(m), m["performance"])] |= r if wanted is None else (r & wanted)
    return dict(out)


def collect(data: Path, split: str, workers: int, wanted=None, per_piece: int = 0) -> dict:
    """{(piece, performance): fingerprints}; ``wanted``: only these; ``per_piece``: so many performances of a piece."""
    meta = SegmentStore(data / split).meta
    if per_piece:
        seen = defaultdict(list)
        for m in meta:
            if m["performance"] not in seen[piece(m)]:
                seen[piece(m)].append(m["performance"])
        keep = {(p, x) for p, xs in seen.items() for x in xs[:per_piece]}
        idx = [i for i, m in enumerate(meta) if (piece(m), m["performance"]) in keep]
    else:
        idx = list(range(len(meta)))
    jobs = [(str(data / split), str(data / "vocab.json"), idx[k:k + 500], wanted) for k in range(0, len(idx), 500)]
    out = defaultdict(set)
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            parts = list(ex.map(_chunk, jobs))
    else:
        parts = map(_chunk, jobs)
    for part in parts:
        for k, v in part.items():
            out[k] |= v
    return out


def by_piece(perfs: dict) -> dict:
    out = defaultdict(set)
    for (p, _), v in perfs.items():
        out[p] |= v
    return out


def overlaps(tests: dict, trains: dict) -> list[tuple[float, str, str, int]]:
    """(share of the test piece's runs, test piece, training piece, runs), the largest first."""
    where = defaultdict(list)
    for p, v in tests.items():
        for r in v:
            where[r].append(p)
    res = []
    for q, v in trains.items():
        c = Counter(p for r in v for p in where.get(r, ()))
        res += [(n / len(tests[p]), p, q, n) for p, n in c.items()]
    return sorted(res, reverse=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--per-piece", type=int, default=3, help="performances of a training piece read (its score is the same)")
    ap.add_argument("--out", default="outputs/audit")
    args = ap.parse_args(argv)
    data = Path(args.data)
    have = lambda s: (data / s / "index.npy").exists()  # noqa: E731
    L = ["# Leak audit: test pieces found in the training data by their music", "", __doc__.split("\n\n", 2)[2].strip(), ""]
    rep: dict = {"pairs": {}, "calibration": {}}
    for tests, trains in ((TESTS, TRAINS), (("val",), ("train",))):
        for t in (x for x in tests if have(x)):
            perfs = collect(data, t, args.workers)
            pieces = {p: v for p, v in by_piece(perfs).items() if len(v) >= 20}
            small = len(by_piece(perfs)) - len(pieces)
            # what the same work and different works look like here
            group = defaultdict(list)
            for (p, _), v in perfs.items():
                if len(v) >= 20:
                    group[p].append(v)
            same = [len(g[0] & g[1]) / len(g[1]) for g in group.values() if len(g) > 1]
            other = [max([s for s, a, b, _ in ov if a == p and a != b], default=0.0)
                     for ov in [overlaps(pieces, pieces)] for p in pieces]
            q = lambda x: " / ".join(f"{np.quantile(x, z):.0%}" for z in (0.1, 0.5, 0.9)) if x else "-"  # noqa: E731
            L += [f"## {t}: {len(pieces)} pieces" + (f" ({small} more too short to fingerprint)" if small else ""), "",
                  f"- two performances of one work share (10% / 50% / 90% of works): {q(same)} (n = {len(same)})",
                  f"- a work and the most similar other work of this set: {q(other)}, at most {max(other, default=0):.0%}", ""]
            rep["calibration"][t] = {"same": same, "other": other}
            wanted = set().union(*pieces.values()) if pieces else set()
            for s in (x for x in trains if have(x)):
                ov = overlaps(pieces, by_piece(collect(data, s, args.workers, wanted, args.per_piece)))
                hit = [x for x in ov if x[0] >= FLAG]
                best = {}
                for share, p, *_ in ov:
                    best.setdefault(p, share)
                L.append(f"**against {s}:** {len({x[1] for x in hit})} of {len(pieces)} test pieces share {FLAG:.0%} or more with a training "
                         f"piece; the largest share of the others is {max([best.get(p, 0) for p in pieces if best.get(p, 0) < FLAG], default=0):.0%}")
                if hit:
                    L += ["", "| share of the test piece | test piece | training piece |", "|---|---|---|"]
                    L += [f"| {share:.0%} ({n} runs) | {p} | {q_} |" for share, p, q_, n in hit[:60]]
                    if len(hit) > 60:
                        L.append(f"| ... | {len(hit) - 60} more pairs in leaks.json | |")
                L.append("")
                rep["pairs"][f"{t} / {s}"] = [list(x) for x in hit]
                print(L[-2] if not hit else f"{t} / {s}: {len({x[1] for x in hit})} test pieces flagged", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "leaks.md").write_text("\n".join(L) + "\n")
    (out / "leaks.json").write_text(json.dumps(rep, indent=1))
    print(f"wrote {out / 'leaks.md'}")


if __name__ == "__main__":
    main()
