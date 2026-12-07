"""How much could choosing among candidate grids gain? For each performance, the best of several whole-piece systems
that differ only in their grid (meter model seeds, beat trackers), chosen WITH the ground truth: the most a learned
grid selector (a ranking model over the candidates' scores) could gain. A small number here means that direction is
not worth building.

    python3 scripts/grid_oracle.py --results outputs/system_eval_val/results.json \\
        --base v2_nl_gq_tpgs_meter_v4_gq_pmhs_d95_tidy_jf_bd_pm_rpm_hos --cands A B C --out outputs/roadmap2/grid_oracle_val.md

Standard library only.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_systems import load, paired  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="outputs/system_eval/results.json")
    ap.add_argument("--base", required=True)
    ap.add_argument("--cands", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    res = load(args.results)
    systems = [args.base] + [c for c in args.cands if c != args.base]
    conds = sorted({c for (s, c) in res if s == args.base})
    lines = [f"# Grid oracle: the best of {len(systems)} grids per performance, chosen with the truth", "",
             f"Base `{args.base}`; candidates: " + ", ".join(f"`{s}`" for s in systems[1:]), "",
             "MUSTER mean error, lower is better. Oracle: each performance's lowest over the base and the candidates "
             "it has scores for; the interval is the paired bootstrap over pieces (scripts/compare_systems.py).", ""]
    for cond in conds:
        base = res.get((args.base, cond), {})
        if not base:
            continue
        have = {s: res.get((s, cond), {}) for s in systems}
        oracle, wins = {}, defaultdict(int)
        for p, v in base.items():
            opts = {s: have[s][p] for s in systems if p in have[s]}
            best = min(opts, key=opts.get)
            oracle[p] = opts[best]
            wins[best] += 1
        r = paired(oracle, base)
        lines += [f"## {cond} ({len(base)} performances)", "", "| system | mean | chosen by the oracle |", "|---|---|---|"]
        for s in systems:
            vals = [have[s][p] for p in base if p in have[s]]
            if vals:
                lines.append(f"| `{s}` | {sum(vals) / len(vals):.2f} | {wins[s]} |")
        lines += [f"| **oracle** | **{sum(oracle.values()) / len(oracle):.2f}** | |", "",
                  f"Oracle minus base: {r['mean']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]", ""]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
