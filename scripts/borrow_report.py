"""The pilots of pace/borrow.sh -> outputs/borrow/report.md.

    python scripts/borrow_report.py --workers 8

A  whole pieces, MUSTER mean error: three note labellers (attention over seconds; and semitones, after DuET; and the
   metrical grid, ours), each pair compared, per seed and over both seeds (each performance's error averaged over the
   seeds), paired, 95% bootstrap over pieces (scripts/compare_systems.py). Negative = better.
B  windows, F1: half of the decoder's history hidden (hist50: any token; metr50, ours: only where-in-the-bar tokens)
   minus hyp_real (pace/hypotheses.sh), and metr50 minus hist50, both seeds, 95% bootstrap over pieces
   (scripts/hypotheses_report.py). Positive = better.
"Worth a full run": the interval is clear of 0 on the good side somewhere, clear of it on the bad side nowhere.
Our extension has to beat both our model as it is and the papers' idea to count as an improvement of its own.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_systems import load, paired  # noqa: E402
from scripts.hypotheses_report import compare, count_file  # noqa: E402
from src.eval.plan import SPLITS  # noqa: E402

# what is compared: (title, new, old)
A_TESTS = (("the papers' idea: time-pitch attention against ours as it is", "nl_gq_tp_p20k", "nl_gq_p20k"),
           ("our extension: grid-aware attention against ours as it is", "nl_gq_tpg_p20k", "nl_gq_p20k"),
           ("our extension against the papers' idea", "nl_gq_tpg_p20k", "nl_gq_tp_p20k"))
S_TESTS = (("successor attention against ours as it is", "nl_gq_s_p20k", "nl_gq_p20k"),
           ("successor and grid-aware attention against ours as it is", "nl_gq_tpgs_p20k", "nl_gq_p20k"),
           ("grid-aware attention on top of successor attention", "nl_gq_tpgs_p20k", "nl_gq_s_p20k"))
B_TESTS = (("the papers' idea: any token hidden, against nothing hidden", "hist50", "hyp_real"),
           ("our extension: where-in-the-bar tokens hidden, against nothing hidden", "metr50", "hyp_real"),
           ("our extension against the papers' idea", "metr50", "hist50"))
SETS = (("outputs/system_eval", ("real", "clean")), ("outputs/system_eval_gangqinpu", ("gangqinpu_real", "gangqinpu")))


def system(scores: dict, nl: str) -> str | None:
    """The scored system of this labeller on meter_v4_gq_pmhs with our PM2S's beats."""
    names = {s for s, _ in scores if s.startswith(f"v2_{nl}_meter_v4_gq_pmhs_d95_tidy") and s.endswith("_hos")}
    if len(names) > 1:
        raise SystemExit(f"{nl}: several systems: {sorted(names)}")
    return next(iter(names), None)


def word(lo: float, hi: float, good: int) -> str:
    """good = +1: higher is better; -1: lower is better."""
    if lo * good > 0 and hi * good > 0:
        return "better"
    return "worse" if lo * good < 0 and hi * good < 0 else "level"


def verdict(words: list[str]) -> str:
    if not words:
        return "no result yet"
    return "worth a full run" if "better" in words and "worse" not in words else "not worth a full run"


COND = ("clean", "real", "periscope", "gangqinpu")


def write(out: str, lines: list[str]):
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--successor", action="store_true", help="pace/successor.sh's labellers (part A's comparison only)")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    args.out = args.out or ("outputs/successor" if args.successor else "outputs/borrow")
    L = ["# New ideas built on newer papers", "", __doc__.split("\n\n", 2)[2].strip(), "", "## A. Attention in the note labeller", ""]
    data = [(cond, load(Path(root) / "results.json") if (Path(root) / "results.json").exists() else {})
            for root, conds in SETS for cond in conds]
    for title, new, old in (S_TESTS if args.successor else A_TESTS):
        L += [f"### {title}", "", f"`{new}` minus `{old}`", "",
              "| test set | seeds | without | with | difference | 95% interval | |", "|---|---|---|---|---|---|---|"]
        words = []
        for cond, scores in data:
            got = []
            for seed in ("", "_s1"):
                a, b = (scores.get((system(scores, nl + seed), cond)) for nl in (new, old))
                if a and b:
                    got.append((a, b))
            rows = [(str(i), a, b) for i, (a, b) in enumerate(got)]
            if len(got) == 2:
                both = set.intersection(*(set(x) for pair in got for x in pair))
                rows.append(("both", *({p: sum(pair[k][p] for pair in got) / 2 for p in both} for k in (0, 1))))
            for name, a, b in rows:
                r = paired(a, b)
                common = set(a) & set(b)
                w = word(r["lo"], r["hi"], -1)
                if name == "both":
                    words.append(w)
                L.append(f"| {cond} | {name} | {sum(b[p] for p in common) / len(common):.2f} | "
                         f"{sum(a[p] for p in common) / len(common):.2f} | {r['mean']:+.2f} | [{r['lo']:+.2f}, {r['hi']:+.2f}] | {w} |")
        L += ["", f"**{verdict(words)}** (the rows over both seeds decide)", ""]
    if args.successor:
        L += ["## Windows on the true grid: written-length accuracy", "", "| labeller | trust in the pointer | " + " | ".join(COND) + " |",
              "|---|---|" + "---|" * len(COND)]
        for nl in [n + s for n in ("nl_gq_p20k", "nl_gq_s_p20k", "nl_gq_tpgs_p20k") for s in ("", "_s1")]:
            run = Path("outputs/runs") / nl
            ev = json.loads((run / "eval_pieces_best.json").read_text()) if (run / "eval_pieces_best.json").exists() else {}
            w = json.loads((run / "succ.json").read_text())["weight"] if (run / "succ.json").exists() else "-"
            L.append(f"| {nl} | {w} | " + " | ".join(f"{ev[c]['grid_true']['duration_acc']:.3f}" if "grid_true" in ev.get(c, {}) else "-" for c in COND) + " |")
        return write(args.out, L)
    L += ["## B. The decoder's history hidden in training", ""]
    runs, jobs = Path("outputs/runs"), {}
    for arm in ("hyp_real", "hist50", "metr50"):
        for s in (0, 1):
            for cond in ("periscope", "real"):
                p = runs / f"{arm}_s{s}" / f"pred_pieces_best_{cond}.jsonl"
                if p.exists():
                    jobs[(arm, s, cond)] = (str(p), f"data/processed/{SPLITS[cond]}", "data/processed/vocab.json")
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as ex:
            counts = dict(zip(jobs, ex.map(count_file, jobs.values())))
    else:
        counts = dict(zip(jobs, map(count_file, jobs.values())))
    for title, new, old in B_TESTS:
        L += [f"### {title}", "", f"`{new}` minus `{old}`", "",
              "| test set | decoding | metric | without | with | difference | 95% interval | per seed | |", "|---|---|---|---|---|---|---|---|---|"]
        words = []
        for cond in ("periscope", "real"):
            for mode in ("guarded", "chained"):
                if not all(mode in counts.get((x, s, cond), {}) for x in (new, old) for s in (0, 1)):
                    continue
                for metric in ("note", "onset", "bar"):
                    r = compare([counts[(new, s, cond)][mode] for s in (0, 1)], [counts[(old, s, cond)][mode] for s in (0, 1)], metric)
                    w = word(r["lo"], r["hi"], 1) if min(r["per_seed"]) * max(r["per_seed"]) > 0 else "level"
                    words.append(w)
                    L.append(f"| {cond} | {mode} | {metric} F1 | {r['b']:.3f} | {r['a']:.3f} | {r['diff']:+.3f} | "
                             f"[{r['lo']:+.3f}, {r['hi']:+.3f}] | {', '.join(f'{x:+.3f}' for x in r['per_seed'])} | {w} |")
        L += ["", f"**{verdict(words)}**", ""]
    write(args.out, L)


if __name__ == "__main__":
    main()
