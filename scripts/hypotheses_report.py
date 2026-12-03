"""H1-H3: the arms of pace/hypotheses.sh compared, with intervals -> outputs/hypotheses/report.md.

    python scripts/hypotheses_report.py --workers 8

Fixed before the runs. Main test set: PERiScoPe's test works (real Transkun transcriptions of works
no arm trained on); "real" (24 ASAP recordings, 11 pieces) is reported next to it.

  H1  hyp_noise - hyp_clean   note F1, guarded decoding
  H3  hyp_real  - hyp_noise   note F1, guarded decoding
  H2  hyp_ctx   - hyp_real    onset F1 and bar F1, chained decoding

Each difference is the mean over seeds of the micro F1 difference, with a 95% bootstrap interval over
pieces (the same resampled pieces for both arms and all seeds). An interval covers the choice of
pieces, not the training seed, so the verdict also needs every seed to agree in sign:
  supported      every main comparison: interval above 0 and every seed above 0
  contradicted   every main comparison: interval below 0 and every seed below 0
  inconclusive   anything else
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval.metrics import _match, flatten  # noqa: E402
from src.eval.plan import SPLITS  # noqa: E402
from src.preprocessing.store import SegmentStore  # noqa: E402
from src.preprocessing.vocab import Vocab  # noqa: E402

ARMS = ("hyp_clean", "hyp_noise", "hyp_real", "hyp_ctx")
CONDS = ("periscope", "real", "clean", "synthetic")
MAIN = "periscope"
MODES = ("guarded", "chained", "none", "oracle")
METRICS = ("note", "onset", "bar")
# hypothesis: (with, without, what differs, decoding, metrics of the verdict)
TESTS = {"H1": ("hyp_noise", "hyp_clean", "synthetic transcription noise", "guarded", ("note",)),
         "H2": ("hyp_ctx", "hyp_real", "corrupted contexts in training", "chained", ("onset", "bar")),
         "H3": ("hyp_real", "hyp_noise", "real transcriptions (PERiScoPe)", "guarded", ("note",))}


def window_counts(gt: list[str], pred: list[str]) -> np.ndarray:
    """[metric, (2 x true positives, predicted + true)]: F1 = sum of the first / sum of the second."""
    g, gb, *_ = flatten(gt)
    p, pb, *_ = flatten(pred)
    tp = sum((Counter(n[1] for n in g) & Counter(n[1] for n in p)).values())
    n = len(g) + len(p)
    return np.array([[2 * tp, n], [2 * len(_match(g, p)), n], [2 * len(set(gb) & set(pb)), len(gb) + len(pb)]], float)


def count_file(job) -> dict:
    """{mode: {piece: counts}} of one run's predictions on one test set."""
    pred_file, split, vocab_path = job
    store, vocab = SegmentStore(split), Vocab.load(vocab_path)
    index = {(m["performance"], m["win"]): i for i, m in enumerate(store.meta)}
    out: dict = defaultdict(lambda: defaultdict(lambda: np.zeros((len(METRICS), 2))))
    seen = Counter()
    for line in open(pred_file):
        r = json.loads(line)
        i = index[(r["performance"], r["win"])]
        m = store.meta[i]
        out[r["mode"]][m.get("composition") or m["piece"]] += window_counts(vocab.decode(store.get(i)[2].tolist()), r["pred"])
        seen[r["mode"]] += 1
    short = {k: n for k, n in seen.items() if n != len(store)}
    if short:
        raise SystemExit(f"{pred_file}: {short} windows of {len(store)}: an unfinished evaluation")
    return {k: dict(v) for k, v in out.items()}


def f1(c: np.ndarray) -> np.ndarray:
    return c[..., 0] / np.maximum(c[..., 1], 1)


def compare(a: list[dict], b: list[dict], metric: str, n_boot: int = 10000, seed: int = 0) -> dict:
    """``a`` / ``b``: per seed {piece: counts}. a minus b."""
    k = METRICS.index(metric)
    pieces = sorted(a[0])
    if any(sorted(x) != pieces for x in a + b):
        raise SystemExit("the runs were not evaluated on the same pieces")
    A, B = (np.array([[x[p][k] for p in pieces] for x in arm]) for arm in (a, b))  # seed, piece, 2
    per_seed = f1(A.sum(1)) - f1(B.sum(1))
    w = np.random.default_rng(seed).multinomial(len(pieces), np.full(len(pieces), 1 / len(pieces)), size=n_boot)
    boot = (f1(np.einsum("bp,spk->bsk", w, A)) - f1(np.einsum("bp,spk->bsk", w, B))).mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"a": float(f1(A.sum(1)).mean()), "b": float(f1(B.sum(1)).mean()), "diff": float(per_seed.mean()),
            "lo": float(lo), "hi": float(hi), "per_seed": per_seed.tolist(), "pieces": len(pieces)}


def verdict(rows: list[dict]) -> str:
    if rows and all(r["lo"] > 0 and min(r["per_seed"]) > 0 for r in rows):
        return "supported"
    if rows and all(r["hi"] < 0 and max(r["per_seed"]) < 0 for r in rows):
        return "contradicted"
    return "inconclusive"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--runs-dir", default="outputs/runs")
    ap.add_argument("--out", default="outputs/hypotheses")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    data, runs = Path(args.data), Path(args.runs_dir)
    want = [int(s) for s in args.seeds.split(",")]
    files, notes = {}, []
    for arm in ARMS:
        for s in want:
            run = runs / f"{arm}_s{s}"
            st = json.loads((run / "status.json").read_text()) if (run / "status.json").exists() else {}
            if st.get("phase") != "done":
                notes.append(f"{run.name}: training not finished (step {st.get('step', 0)}), left out")
                continue
            for cond in CONDS:
                p = run / f"pred_pieces_best_{cond}.jsonl"
                if p.exists():
                    files[(arm, s, cond)] = p
                else:
                    notes.append(f"{run.name}: not evaluated on {cond}")
    jobs = [(str(p), str(data / SPLITS[c]), str(data / "vocab.json")) for (_, _, c), p in files.items()]
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as ex:
            counts = dict(zip(files, ex.map(count_file, jobs)))
    else:
        counts = dict(zip(files, map(count_file, jobs)))

    lines = ["# H1-H3: controlled tests", "", __doc__.split("\n\n", 2)[2].strip(), ""]
    result: dict = {"notes": notes, "tests": {}}
    for h, (w, wo, what, mode, main_metrics) in TESTS.items():
        rows, table = [], []
        for cond in CONDS:
            seeds = [s for s in want if mode in counts.get((w, s, cond), {}) and mode in counts.get((wo, s, cond), {})]
            if not seeds:
                continue
            for metric in METRICS:
                r = compare([counts[(w, s, cond)][mode] for s in seeds], [counts[(wo, s, cond)][mode] for s in seeds], metric)
                r.update(condition=cond, metric=metric, seeds=seeds)
                is_main = cond == MAIN and metric in main_metrics
                r["main"] = is_main
                table.append(r)
                if is_main:
                    rows.append(r)
        v = "no result yet" if len(rows) < len(main_metrics) else verdict(rows)
        if rows and any(r["seeds"] != want for r in rows):
            v += f" (only seeds {rows[0]['seeds']})"
        result["tests"][h] = {"verdict": v, "with": w, "without": wo, "mode": mode, "rows": table}
        lines += [f"## {h}: {what}: **{v}**", "", f"`{w}` minus `{wo}`, {mode} decoding. **Bold**: decides the verdict.", "",
                  "| test set | pieces | metric | without | with | difference | 95% interval | per seed |", "|---|---|---|---|---|---|---|---|"]
        for r in table:
            m = f"**{r['metric']} F1**" if r["main"] else f"{r['metric']} F1"
            lines.append(f"| {r['condition']} | {r['pieces']} | {m} | {r['b']:.3f} | {r['a']:.3f} | {r['diff']:+.3f} | "
                         f"[{r['lo']:+.3f}, {r['hi']:+.3f}] | {', '.join(f'{x:+.3f}' for x in r['per_seed'])} |")
        lines.append("")
    lines += ["## Every arm (mean over seeds)", "", "note / onset / bar F1", "",
              "| arm | test set | " + " | ".join(MODES) + " |", "|---|---|" + "---|" * len(MODES)]
    for arm in ARMS:
        for cond in CONDS:
            cells = []
            for mode in MODES:
                xs = [f1(sum(counts[(arm, s, cond)][mode].values())) for s in want if mode in counts.get((arm, s, cond), {})]
                cells.append(" / ".join(f"{x:.3f}" for x in np.mean(xs, 0)) if xs else "-")
            lines.append(f"| {arm} | {cond} | " + " | ".join(cells) + " |")
    if notes:
        lines += ["", "## Missing", ""] + [f"- {n}" for n in notes]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(lines) + "\n")
    (out / "report.json").write_text(json.dumps(result, indent=1))
    for h, t in result["tests"].items():
        print(f"{h}: {t['verdict']}")
    print(f"wrote {out / 'report.md'}")


if __name__ == "__main__":
    main()
