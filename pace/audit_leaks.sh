#!/bin/bash
# Are test pieces in the training data under another name? (on the login node from the repo root; 1 CPU job, < 1 h)
#   bash pace/audit_leaks.sh        -> outputs/audit/leaks.md      (scripts/audit_leaks.py)
set -euo pipefail
id=$(sbatch --parsable -J audit -o slurm-audit-%j.out -c 16 --mem=96G -t 2:00:00 \
  --wrap="source pace/common.sh; export OMP_NUM_THREADS=1; python scripts/audit_leaks.py --workers 16")
echo "job $id -> outputs/audit/leaks.md"
