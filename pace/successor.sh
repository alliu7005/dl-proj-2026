#!/bin/bash
# Successor attention in the note labeller, as a pilot (on the login node from the repo root, after git pull; 6 jobs):
#   bash pace/successor.sh
#
# 97-98% of the written notes of the PERiScoPe and ASAP test scores end exactly where another note starts, yet the
# labeller picks a length as one of 330 unrelated classes. With --successor each note also points at the note its
# written length reaches (src/labeller.py), and decoding weighs both. nl_gq's recipe for 20k steps, two seeds each:
#   nl_gq_p20k       as it is (pace/borrow.sh trains it too: skipped when done)
#   nl_gq_s_p20k     + successor attention
#   nl_gq_tpgs_p20k  + successor attention and grid-aware attention (pace/borrow.sh)
# then whole pieces with the final system's grid (meter_v4_gq_pmhs on our PM2S's beats) -> outputs/successor/report.md.
# Queued behind pace/borrow.sh (w_report), else pace/hypotheses.sh (hreport), if they are. Nothing is published. Cut off by
# a time limit: run it again once nothing of it is queued (it resumes).
set -euo pipefail
BD=${BD:-$HOME/scratch/beyer_dai}
GQOUT=outputs/system_eval_gangqinpu
for f in "$BD/MIDI2ScoreTF.ckpt" outputs/runs/pm2s_hos/best.pt outputs/runs/meter_v4_gq_pmhs/best.pt \
  data/processed/train/notelabels.npz data/processed/train_gangqinpu/notelabels.npz \
  outputs/system_eval/manifest.json "$GQOUT/manifest.json"; do
  [ -s "$f" ] || { echo "no $f: an earlier round makes it (pace/README.md)"; exit 1; }
done
if squeue -u "$USER" -h -o %j | grep -qE '^y_'; then echo "these jobs are queued or running already"; exit 1; fi
mkdir -p outputs/successor
G=(--gres=gpu:1 "--constraint=${GPUS:-cuda13}")
JOBS="PUBLISH=0 bash pace/v2_jobs.sh"
PMENV="source pace/common.sh; export PM2S_WEIGHTS=\"\$SLURM_SUBMIT_DIR/outputs/runs/pm2s_hos/best.pt\" PM2S_TAG=hos"
GQSYS="SYS_ARGS=\"--manifest $GQOUT/manifest.json --out $GQOUT --conditions gangqinpu,gangqinpu_real\""
BDENV="module load anaconda3; eval \"\$(conda shell.bash hook)\"; conda activate bd311; export PYTHONUNBUFFERED=1; cd \"\$SLURM_SUBMIT_DIR\""
SCORE="python scripts/beyer_dai.py score --repo $BD/MIDI2ScoreTransformer --jobs 16 --systems all"
first=$(squeue -u "$USER" -h -n w_report -o %i | head -n 1)
[ -n "$first" ] || first=$(squeue -u "$USER" -h -n hreport -o %i | head -n 1)
after=()
[ -z "$first" ] || after=("--dependency=afterany:$first")
submit() {  # name, sbatch arguments -> ID
  local name=$1
  shift
  ID=$(sbatch --parsable -J "$name" -o "slurm-$name-%j.out" --kill-on-invalid-dep=yes "$@")
  echo "$name: job $ID"
}
submit y_train0 "${G[@]}" -c 24 --mem=128G -t 8:00:00 ${after[@]+"${after[@]}"} --wrap="source pace/common.sh; $JOBS labellers nl_gq_p20k nl_gq_s_p20k nl_gq_tpgs_p20k"
t0=$ID
submit y_train1 "${G[@]}" -c 24 --mem=128G -t 8:00:00 ${after[@]+"${after[@]}"} --wrap="source pace/common.sh; $JOBS labellers nl_gq_p20k_s1 nl_gq_s_p20k_s1 nl_gq_tpgs_p20k_s1"
t1=$ID
SPECS=""
for nl in nl_gq_p20k nl_gq_s_p20k nl_gq_tpgs_p20k nl_gq_p20k_s1 nl_gq_s_p20k_s1 nl_gq_tpgs_p20k_s1; do SPECS="$SPECS $nl+meter_v4_gq_pmhs:tidy,d95,pm,rpm,missing"; done
submit y_asap "${G[@]}" -c 8 --mem=48G -t 6:00:00 "--dependency=afterok:$t0:$t1" --wrap="$PMENV; $JOBS systems$SPECS"
a=$ID
submit y_gq "${G[@]}" -c 8 --mem=48G -t 6:00:00 "--dependency=afterok:$t0:$t1" --wrap="$PMENV; $GQSYS $JOBS systems$SPECS"
g=$ID
submit y_score -c 16 --mem=64G -t 4:00:00 "--dependency=afterany:$a:$g" --wrap="$BDENV; $SCORE; $SCORE --manifest $GQOUT/manifest.json --out $GQOUT --conditions gangqinpu,gangqinpu_real"
submit y_report -c 8 --mem=32G -t 2:00:00 "--dependency=afterany:$ID" --wrap="source pace/common.sh; python scripts/borrow_report.py --workers 8 --successor"
echo "outputs/successor/report.md after y_report${first:+ (the GPU jobs wait for job $first)}"
