"""The sixteenth round's part B report (pace/v2_round16b.sh) -> outputs/round16b/report.md (+ report.json).

    python3 scripts/round16b_report.py

1. The team's published release (Hugging Face: nl_gq_mc + meter_v4_gq, _jf_bd, Beat This!'s beats)
   against the candidate (nl_gq + meter_v4_gq_pmhs on PM2S's beats, _jf), with and without beat
   decoding, and against the older release configuration and seq2seq.
2. The candidate with beat decoding against seq2seq given PM2S's beats (_spm, round 15's best on
   real ASAP): is that lead beyond chance?
3. Round 16's ptr_tsp meter (the time-signature prior) in the candidate, against the candidate.
4. Every system's MUSTER mean per condition.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_systems import load  # noqa: E402
from scripts.round14_report import PIECE_CONDS, pair_rows  # noqa: E402
from scripts.round15_report import REL, SEQ, SEQ_PM, TEAM, cand, cand_bd  # noqa: E402

C = cand("meter_v4_gq_pmhs")
CBD = cand_bd()
TSP = cand("meter_v4_gq_pmhs_ptr_tsp")
NAMES = ((TEAM, "the team's release"), (REL, "the older release configuration"), (C, "the candidate"),
         (CBD, "the candidate + beat decoding"), (TSP, "the candidate, ptr_tsp meter"),
         (SEQ, "seq2seq"), (SEQ_PM, "seq2seq, PM2S's beats"))


def mean_rows(res: dict) -> list:
    L = ["| system | | " + " | ".join(c for c, _ in PIECE_CONDS) + " |", "|---|---|" + "---|" * len(PIECE_CONDS)]
    for s, name in NAMES:
        cells = []
        for cond, key in PIECE_CONDS:
            v = res[key].get((s, cond))
            cells.append(f"{sum(v.values()) / len(v):.2f} ({len(v)})" if v else "-")
        if any(c != "-" for c in cells):
            L.append(f"| {name} | `{s}` | " + " | ".join(cells) + " |")
    return L


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--asap", default="outputs/system_eval/results.json")
    ap.add_argument("--gq", default="outputs/system_eval_gangqinpu/results.json")
    ap.add_argument("--out", default="outputs/round16b")
    args = ap.parse_args(argv)
    res = {k: (load(p) if Path(p).exists() else {}) for k, p in (("asap", args.asap), ("gq", args.gq))}
    rep = {}
    L = ["# Round 16b: the team's release measured, the candidate against seq2seq", "",
         "Whole pieces: MUSTER mean error (lower is better), A - B per performance (negative: A better), 95% bootstrap "
         "interval over pieces, **bold** beyond chance.", "",
         "## 1. The candidate against the team's release", ""]
    rows, rep["release"] = pair_rows(res, [(CBD, TEAM), (C, TEAM), (TEAM, REL), (SEQ, TEAM), (SEQ_PM, TEAM)])
    L += rows + ["", "## 2. The candidate against seq2seq given PM2S's beats", ""]
    rows, rep["seq2seq"] = pair_rows(res, [(CBD, SEQ_PM), (C, SEQ_PM)])
    L += rows + ["", "## 3. The time-signature prior's meter in the candidate", ""]
    rows, rep["tsp"] = pair_rows(res, [(TSP, C)])
    L += rows + ["", "## 4. MUSTER mean per condition (performances scored)", ""]
    L += mean_rows(res) + [""]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(L) + "\n")
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
