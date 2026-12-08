#!/bin/bash
# OMR-NED (Rubato's metric, arXiv 2605.24291) of our best system and Beyer & Dai on the ASAP test's real
# performances with audio (Transkun's transcription, and the performance MIDI), against the ASAP scores (on the login node from the repo root):
#   bash pace/omr_ned.sh            [SYSTEMS=a,b to choose; finished pairs are skipped on a rerun]
# K CPU jobs (default 12; the queue caps jobs per user), each scoring every K-th (system, performance) pair:
# musicdiff takes minutes on a short piece, longer on a long one.
# -> outputs/system_eval/omr_ned/results.md
set -euo pipefail
ENV=${OMRNED_ENV:-$HOME/scratch/omrned}
if [ ! -x "$ENV/bin/python" ]; then
  module load anaconda3; eval "$(conda shell.bash hook)"; conda activate bd311
  python -m venv "$ENV" && "$ENV/bin/pip" install -q musicdiff
fi
SYS=${SYSTEMS:+--systems $SYSTEMS}
N=$("$ENV/bin/python" scripts/omr_ned.py count $SYS)
K=${K:-12}
ID=$(sbatch --parsable -J omrned -o "slurm-omrned-%A_%a.out" -c 1 --mem=${MEM:-128G} -t 16:00:00 --array=0-$((K - 1)) \
  --wrap="export OMP_NUM_THREADS=1; $ENV/bin/python scripts/omr_ned.py rate --task \$SLURM_ARRAY_TASK_ID --of $K $SYS")
echo "omrned: array $ID ($K jobs for $N pairs)"
R=$(sbatch --parsable -J omrned_report -o "slurm-omrned_report-%j.out" -c 1 --mem=4G -t 0:30:00 \
  --dependency=afterany:$ID --wrap="$ENV/bin/python scripts/omr_ned.py report $SYS")
echo "omrned_report: job $R -> outputs/system_eval/omr_ned/results.md"
