#!/bin/bash
# The results so far, as one .tgz on stdout, for pulling to a laptop over a single ssh connection
# (nothing else may go to stdout: messages go to stderr). It pulls the repo first (the paired comparisons
# with the latest pairs). From Windows PowerShell (cmd's redirection keeps the bytes; PowerShell 5.1's
# pipes and > do not):
#
#   Set-Location "<repo>"; New-Item -ItemType Directory -Force outputs\pace_pull | Out-Null; Set-Location outputs\pace_pull; cmd /c "ssh dmai37@login-ice.pace.gatech.edu bash scratch/dl-proj-2026/pace/bundle_results.sh > bundle.tgz"; tar xzf bundle.tgz; Remove-Item bundle.tgz
#
# -> outputs/pace_pull/outputs/...: the whole-piece scores (ASAP, Gangqinpu: results.md / .json) and their
# paired comparisons, made again here so they cover every system scored; each meter model's (and meter
# ensemble's) evaluation; the v6 labellers' piece scores and beat decoding; the Beat This! fine-tunes' status and metrics; the queue and the last two days' jobs (pace_status.txt).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
git pull -q 1>&2 || echo "git pull failed: the bundle is from the code as it is" >&2
G=outputs/system_eval_gangqinpu
if [ -f outputs/system_eval/results.json ]; then
  python3 scripts/compare_systems.py > /dev/null || echo "compare_systems (ASAP) failed" >&2
fi
if [ -f $G/results.json ]; then
  python3 scripts/compare_systems.py --results $G/results.json --out $G/paired.md --ablation '' > /dev/null \
    || echo "compare_systems (Gangqinpu) failed" >&2
fi
{
  echo "# $(date '+%Y-%m-%d %H:%M')"
  echo "## squeue"
  squeue -u "$USER" -o "%.10i %.9j %.8T %.10M %.10l %.20S %.20r" 2>&1
  echo "## sacct, the last 48 h"
  sacct -u "$USER" -S now-48hours -X -o JobID,JobName%10,State%14,ExitCode,Elapsed,Start,End 2>&1
} > outputs/pace_status.txt
files=()
for f in outputs/pace_status.txt \
         outputs/system_eval/results.md outputs/system_eval/results.json outputs/system_eval/paired.md \
         $G/results.md $G/results.json $G/paired.md \
         outputs/runs/meter_v*/eval_meter*.json outputs/runs/meter_v*/status.json \
         outputs/runs/meter_pmhs_ens*/eval_meter*.json outputs/runs/meter_*_ens*/decode.json \
         outputs/runs/nl_v6*/beat_decode.json outputs/runs/nl_v6*/eval_pieces_*.json outputs/runs/nl_v6*/status.json \
         outputs/beat_this/bt_*/status.json outputs/beat_this/bt_*/metrics.csv; do
  [ -f "$f" ] && files+=("$f")
done
echo "bundling ${#files[@]} files" >&2
tar czhf - "${files[@]}"   # h: a symlinked run (meter_v3_tp -> ...) as its files (Windows tar cannot make links)
