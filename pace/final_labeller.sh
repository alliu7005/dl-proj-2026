#!/bin/bash
# The successor-attention labellers at full length (on the login node from the repo root, after git pull):
#   bash pace/final_labeller.sh
#
# outputs/successor/report.md: at 20k steps, successor attention beat nl_gq_p20k on ASAP (real -0.41, clean -0.24, both
# seeds); grid-aware attention on top was level. Here both, at nl_gq's own recipe (early stopping, no step cap), two seeds:
#   nl_gq_s, nl_gq_s_s1          + successor attention
#   nl_gq_tpgs, nl_gq_tpgs_s1    + successor and grid-aware attention
# Each with the final grid (meter_v4_gq_pmhs on our PM2S's beats), on whole pieces of:
#   validation (outputs/system_eval_val: 22 real, 104 clean): THE PICK is made here, nl_gq as the reference
#   test (outputs/system_eval, outputs/system_eval_gangqinpu): reported for the pick, not used to choose
# -> outputs/final_labeller/{val,test,gangqinpu}.md (paired against nl_gq) and the usual results.md tables.
# Each seed trains in three 8-hour jobs, one after another: a later one resumes, or finds it done and only evaluates.
# Still not done after those: run this again once none of its jobs is queued (finished runs are skipped).
# Nothing is published (PUBLISH=0).
set -euo pipefail
BD=${BD:-$HOME/scratch/beyer_dai}
V=outputs/system_eval_val
GQOUT=outputs/system_eval_gangqinpu
OUT=outputs/final_labeller
for f in "$BD/MIDI2ScoreTF.ckpt" outputs/runs/pm2s_hos/best.pt outputs/runs/meter_v4_gq_pmhs/best.pt \
  outputs/runs/nl_gq/best.pt data/processed/train/notelabels.npz data/processed/train_gangqinpu/notelabels.npz \
  outputs/system_eval/manifest.json "$GQOUT/manifest.json" "$V/manifest.json" "$V/beats_synth.npz"; do
  [ -s "$f" ] || { echo "no $f: an earlier round makes it (pace/README.md)"; exit 1; }
done
if squeue -u "$USER" -h -o %j | grep -qE '^f_'; then echo "these jobs are queued or running already"; exit 1; fi
mkdir -p "$OUT"
G=(--gres=gpu:1 "--constraint=${GPUS:-cuda13}")
JOBS="PUBLISH=0 bash pace/v2_jobs.sh"
PMENV="source pace/common.sh; export PM2S_WEIGHTS=\"\$SLURM_SUBMIT_DIR/outputs/runs/pm2s_hos/best.pt\" PM2S_TAG=hos"
GQSYS="SYS_ARGS=\"--manifest $GQOUT/manifest.json --out $GQOUT --conditions gangqinpu,gangqinpu_real\""
VALSYS="SYS_ARGS=\"--manifest $V/manifest.json --out $V --conditions clean,real --tracked data/processed/val_transcribed --synth-beats $V/beats_synth.npz\""
BDENV="module load anaconda3; eval \"\$(conda shell.bash hook)\"; conda activate bd311; export PYTHONUNBUFFERED=1; cd \"\$SLURM_SUBMIT_DIR\""
SCORE="python scripts/beyer_dai.py score --repo $BD/MIDI2ScoreTransformer --jobs 16 --systems all"
submit() {  # name, sbatch arguments -> ID
  local name=$1
  shift
  ID=$(sbatch --parsable -J "$name" -o "slurm-$name-%j.out" --kill-on-invalid-dep=yes "$@")
  echo "$name: job $ID"
}
ends=""
for seed in 0 1; do
  if [ "$seed" = 0 ]; then runs="nl_gq_s nl_gq_tpgs"; else runs="nl_gq_s_s1 nl_gq_tpgs_s1"; fi
  dep=()
  for part in a b c; do
    submit "f_train${seed}${part}" "${G[@]}" -c 24 --mem=128G -t 8:00:00 ${dep[@]+"${dep[@]}"} \
      --wrap="source pace/common.sh; $JOBS labellers $runs"
    dep=("--dependency=afterany:$ID")
  done
  ends="$ends:$ID"
done
NEW="nl_gq_s nl_gq_tpgs nl_gq_s_s1 nl_gq_tpgs_s1"
GRID="meter_v4_gq_pmhs:tidy,d95,pm,rpm,missing"
SPECS=""
for nl in $NEW; do SPECS="$SPECS $nl+$GRID"; done
submit f_val "${G[@]}" -c 8 --mem=48G -t 6:00:00 "--dependency=afterany$ends" --wrap="$PMENV; $VALSYS $JOBS systems nl_gq+$GRID$SPECS"
v=$ID
submit f_asap "${G[@]}" -c 8 --mem=48G -t 6:00:00 "--dependency=afterany$ends" --wrap="$PMENV; $JOBS systems$SPECS"
a=$ID
submit f_gq "${G[@]}" -c 8 --mem=48G -t 6:00:00 "--dependency=afterany$ends" --wrap="$PMENV; $GQSYS $JOBS systems$SPECS"
g=$ID
submit f_score -c 16 --mem=64G -t 6:00:00 "--dependency=afterany:$v:$a:$g" \
  --wrap="$BDENV; $SCORE --manifest $V/manifest.json --out $V --conditions clean,real; $SCORE; $SCORE --manifest $GQOUT/manifest.json --out $GQOUT --conditions gangqinpu,gangqinpu_real"
SYS() { echo "v2_${1}_meter_v4_gq_pmhs_d95_tidy_pm_rpm_hos"; }
PAIRS=""
for nl in $NEW; do PAIRS="$PAIRS --pair $(SYS "$nl") $(SYS nl_gq)"; done
PAIRS="$PAIRS --pair $(SYS nl_gq_tpgs) $(SYS nl_gq_s) --pair $(SYS nl_gq_tpgs_s1) $(SYS nl_gq_s_s1)"
CMP="python scripts/compare_systems.py --ablation ''$PAIRS"
submit f_report -c 2 --mem=8G -t 1:00:00 "--dependency=afterany:$ID" \
  --wrap="source pace/common.sh; $CMP --results $V/results.json --out $OUT/val.md; $CMP --out $OUT/test.md; $CMP --results $GQOUT/results.json --out $OUT/gangqinpu.md"
echo "$OUT/val.md (the pick), $OUT/test.md and $OUT/gangqinpu.md after f_report"
