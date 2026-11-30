"""The sixteenth round's report (pace/v2_round16.sh) -> outputs/round16/report.md (+ report.json).

Part A, the time-signature prior (src/meter.py ts_logprior, eval_meter.py --ts-prior): each meter on
PM2S's beats against its copy with the prior (<meter>_tsp: the same checkpoint, the prior's weight
tuned on validation), downbeat F / time-signature accuracy / the same with 2/4 = 4/4 = 2/2 and 6/8 =
12/8, the tuned weight, and the bars each reads most often wrong; then the performances written in
6/4 (every meter's costliest confusion, 6/4 read as 6/8) with what the baseline meter decoded.

    python3 scripts/round16_report.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

METERS = ["meter_v4_gq_pmhs", "meter_v4_gq_pmhs_ptr", "meter_v4_gq_pmhs_ptr_s1", "meter_v4_gq_pmhs_ptr_s2",
          "meter_v4_gq_pmhs_ptr_ens3", "meter_v4_gq_pmhs_ens4"]
CONDS = ["clean", "real", "periscope", "gangqinpu"]
TAG = "_pm2s_hos"
BASE = "meter_v4_gq_pmhs"


def results(runs: Path, run: str) -> dict:
    f = runs / run / "eval_meter.json"
    return json.loads(f.read_text()) if f.exists() else {}


def cond_of(res: dict, c: str) -> dict | None:
    return res.get(c + TAG)


def weight(runs: Path, run: str):
    f = runs / run / "decode.json"
    return json.loads(f.read_text())["decode"].get("ts_prior_weight") if f.exists() else None


def meter_rows(runs: Path, meters: list) -> tuple[list, dict]:
    L = ["| meter | prior weight | " + " | ".join(CONDS) + " |", "|---|---|" + "---|" * len(CONDS)]
    rep = {}
    for m in meters:
        for run in (m, m + "_tsp"):
            res = results(runs, run)
            if not res:
                continue
            cells, rep[run] = [], {}
            for c in CONDS:
                r = cond_of(res, c)
                if r is None:
                    cells.append("-")
                    continue
                rep[run][c] = {k: r[k] for k in ("grid_downbeat_f", "grid_ts_acc", "grid_ts_acc_equiv")}
                cells.append(f"{r['grid_downbeat_f']:.3f} / {r['grid_ts_acc']:.3f} / {r['grid_ts_acc_equiv']:.3f}")
            w = weight(runs, run) if run.endswith("_tsp") else None
            L.append(f"| `{run}` | {'-' if w is None else w} | " + " | ".join(cells) + " |")
    return L, rep


def delta_rows(rep: dict, meters: list) -> list:
    L = ["| meter | " + " | ".join(CONDS) + " |", "|---|" + "---|" * len(CONDS)]
    for m in meters:
        a, b = rep.get(m), rep.get(m + "_tsp")
        if not a or not b:
            continue
        cells = []
        for c in CONDS:
            if c in a and c in b:
                cells.append(f"{b[c]['grid_downbeat_f'] - a[c]['grid_downbeat_f']:+.3f} / "
                             f"{b[c]['grid_ts_acc'] - a[c]['grid_ts_acc']:+.3f}")
            else:
                cells.append("-")
        L.append(f"| `{m}` | " + " | ".join(cells) + " |")
    return L


def confusion_rows(runs: Path, meters: list, conds=("clean", "real"), top: int = 4) -> list:
    L = ["| meter | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
    for m in meters:
        for run in (m, m + "_tsp"):
            res = results(runs, run)
            if not res:
                continue
            cells = []
            for c in conds:
                r = cond_of(res, c)
                wrong = [x for x in (r or {}).get("ts_confusion", []) if x[0] != x[1]][:top]
                cells.append(", ".join(f"{a}→{b} {n}" for a, b, n in wrong) or "-")
            L.append(f"| `{run}` | " + " | ".join(cells) + " |")
    return L


def six_four_rows(runs: Path, run: str = BASE) -> tuple[list, list]:
    L = ["| condition | performance | decoded (most bars) | ts accuracy | downbeat F |", "|---|---|---|---|---|"]
    found = []
    for c in CONDS:
        f = runs / run / f"meter_scores_{c}{TAG}.json"
        if not f.exists():
            continue
        for r in json.loads(f.read_text()):
            if r.get("true_ts") == "6/4":
                found.append({"condition": c, **{k: r.get(k) for k in ("performance", "decoded_ts", "grid_ts_acc",
                                                                         "grid_downbeat_f")}})
    for r in found:
        L.append(f"| {r['condition']} | {r['performance']} | {r['decoded_ts']} | {r['grid_ts_acc']:.2f} | "
                 f"{r['grid_downbeat_f']:.2f} |")
    if not found:
        L.append("| - | (none, or meter_scores_*.json not written) | | | |")
    return L, found


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default="outputs/runs")
    ap.add_argument("--out", default="outputs/round16")
    args = ap.parse_args(argv)
    runs = Path(args.runs_dir)
    rep = {}
    L = ["# Round 16: the time-signature prior", "",
         "On PM2S's beats (`<condition>_pm2s_hos`): downbeat F / time-signature accuracy / the same with "
         "2/4 = 4/4 = 2/2 and 6/8 = 12/8. `<meter>_tsp`: the same checkpoint and decoder with the written "
         "scores' time-signature prior, its weight tuned on validation (0: the prior did not help there).", "",
         "## 1. Each meter and its copy with the prior", ""]
    rows, rep["meters"] = meter_rows(runs, METERS)
    L += rows + ["", "## 2. The prior's effect (downbeat F / time-signature accuracy, `_tsp` minus the meter)", ""]
    L += delta_rows(rep["meters"], METERS) + ["", "## 3. The bars read most often wrong (written → decoded, bars)", ""]
    L += confusion_rows(runs, METERS) + ["", f"## 4. The performances written in 6/4 (`{BASE}`)", ""]
    rows, rep["six_four"] = six_four_rows(runs)
    L += rows + [""]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(L))
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(f"wrote {out / 'report.md'}")


if __name__ == "__main__":
    main()
