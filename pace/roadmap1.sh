#!/bin/bash
# Roadmap phases 1 and 3 (on the login node from the repo root, after git pull):
#   bash pace/roadmap1.sh
#
# Phase 1, a stronger baseline from what is already measured, on the best labeller (nl_gq_tpgs, seeds 0 and 1):
#   - the beat decoding and the short-bar fix (_jf_bd) on every meter seed;
#   - two more meter seeds (meter_pmhs_s2, _s3: seeds differ by up to 1.5 points), the seed picked on validation;
#   - delete above 0.8 instead of 0.95 (_d80, -0.13 on ASAP MIDI for nl_gq in round 15).
# Phase 3, a meter model trained for NoteBeats' beats (nb_base tracks better than pm2s_hos: Gangqinpu beat F 0.920 against
# 0.864; but with a meter model trained for PM2S it is level on whole pieces). The pmhs recipe again with NoteBeats in
# PM2S's place: its beats on the meter data (Gangqinpu, PERiScoPe), its errors fitted (configs/beat_noise_pm2s_nbbase.json),
# meter_nbhs and _s1 trained on them, then v2 with NoteBeats' beats (systems _pm_rpm_nbbase).
# Whole pieces on validation (the decision), ASAP and Gangqinpu -> outputs/roadmap1/{val,test,gangqinpu}.md, paired.
# Cut off by a time limit: run it again once none of its jobs is queued (finished runs are skipped, the rest resume).
set -euo pipefail
BD=${BD:-$HOME/scratch/beyer_dai}
GQ=${GQ:-data/raw/gangqinpu}
V=outputs/system_eval_val
GQOUT=outputs/system_eval_gangqinpu
OUT=outputs/roadmap1
for f in "$BD/MIDI2ScoreTF.ckpt" outputs/runs/pm2s_hos/best.pt outputs/runs/nb_base/best.pt outputs/runs/meter_pmhs_s1/best.pt \
  outputs/runs/nl_gq_tpgs/best.pt outputs/runs/nl_gq_tpgs_s1/best.pt configs/beat_noise_pm2s_hos.json \
  outputs/system_eval/manifest.json "$GQOUT/manifest.json" "$V/manifest.json" "$V/beats_synth.npz"; do
  [ -s "$f" ] || { echo "no $f: an earlier round makes it (pace/README.md, pace/attention2.sh, pace/note_beats.sh)"; exit 1; }
done
if squeue -u "$USER" -h -o %j | grep -qE '^r1_'; then echo "these jobs are queued or running already"; exit 1; fi
mkdir -p "$OUT"
G=(--gres=gpu:1 "--constraint=${GPUS:-cuda13}")
JOBS="PUBLISH=0 bash pace/v2_jobs.sh"
PMENV="source pace/common.sh; export PM2S_WEIGHTS=\"\$SLURM_SUBMIT_DIR/outputs/runs/pm2s_hos/best.pt\" PM2S_TAG=hos"
NBENV="source pace/common.sh; export PM2S_WEIGHTS=\"\$SLURM_SUBMIT_DIR/outputs/runs/nb_base/best.pt\" PM2S_TAG=nbbase"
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

# training: two PM2S meter seeds; NoteBeats' beats on the meter data and its fitted errors, then its two meter seeds
submit r1_pm "${G[@]}" -c 16 --mem=96G -t 8:00:00 --wrap="$PMENV; $JOBS meters meter_pmhs_s2 meter_pmhs_s3 && $JOBS trackers meter_pmhs_s2 meter_pmhs_s3"
pm=$ID
NBTRACK="[ -s configs/beat_noise_pm2s_nbbase.json ] || { python scripts/track_meter_data.py --release $GQ --trackers pm2s && python scripts/fit_pm2s_noise.py; }"
submit r1_nbtrack "${G[@]}" -c 8 --mem=64G -t 8:00:00 --wrap="$NBENV; $NBTRACK"
submit r1_nb "${G[@]}" -c 16 --mem=96G -t 8:00:00 "--dependency=afterok:$ID" --wrap="$NBENV; $JOBS meters meter_nbhs meter_nbhs_s1 && $JOBS trackers meter_nbhs meter_nbhs_s1"
nb=$ID

J="tidy,d95,jf,bd,pm,rpm,missing"
PMSPECS=""
for nl in nl_gq_tpgs nl_gq_tpgs_s1; do
  for m in meter_v4_gq_pmhs meter_pmhs_s1 meter_pmhs_s2 meter_pmhs_s3; do PMSPECS="$PMSPECS $nl+$m:$J"; done
  PMSPECS="$PMSPECS $nl+meter_v4_gq_pmhs:tidy,d80,jf,bd,pm,rpm,missing"
done
NBSPECS=""
for nl in nl_gq_tpgs nl_gq_tpgs_s1; do
  for m in meter_nbhs meter_nbhs_s1; do NBSPECS="$NBSPECS $nl+$m:$J"; done
  NBSPECS="$NBSPECS $nl+meter_v4_gq_pmhs:$J"   # NoteBeats' beats with the PM2S meter model: what training for them adds
done
ids=""
for set in val asap gq; do
  case $set in val) A="$VALSYS " ;; asap) A="" ;; gq) A="$GQSYS " ;; esac
  submit "r1_${set}_pm" "${G[@]}" -c 8 --mem=48G -t 8:00:00 "--dependency=afterany:$pm" --wrap="$PMENV; $A$JOBS systems$PMSPECS"
  ids="$ids:$ID"
  submit "r1_${set}_nb" "${G[@]}" -c 8 --mem=48G -t 8:00:00 "--dependency=afterany:$nb" --wrap="$NBENV; $A$JOBS systems$NBSPECS"
  ids="$ids:$ID"
done
submit r1_score -c 16 --mem=64G -t 6:00:00 "--dependency=afterany$ids" \
  --wrap="$BDENV; $SCORE --manifest $V/manifest.json --out $V --conditions clean,real; $SCORE; $SCORE --manifest $GQOUT/manifest.json --out $GQOUT --conditions gangqinpu,gangqinpu_real"
S() { echo "v2_${1}_${2}_${3:-d95}_tidy_jf_bd_pm_rpm_${4:-hos}"; }
P=""
for nl in nl_gq_tpgs nl_gq_tpgs_s1; do
  base=$(S $nl meter_v4_gq_pmhs)
  for m in meter_pmhs_s1 meter_pmhs_s2 meter_pmhs_s3; do P="$P --pair $(S $nl $m) $base"; done   # meter seeds
  P="$P --pair $(S $nl meter_v4_gq_pmhs d80) $base"                                               # d80 (read the clean rows)
  P="$P --pair $(S $nl meter_nbhs d95 nbbase) $base --pair $(S $nl meter_nbhs_s1 d95 nbbase) $base" # NoteBeats + its meter
  P="$P --pair $(S $nl meter_nbhs d95 nbbase) $(S $nl meter_v4_gq_pmhs d95 nbbase)"                 # what its own meter adds
done
CMP="python scripts/compare_systems.py --ablation ''$P"
submit r1_report -c 2 --mem=8G -t 1:00:00 "--dependency=afterany:$ID" \
  --wrap="source pace/common.sh; $CMP --results $V/results.json --out $OUT/val.md; $CMP --out $OUT/test.md; $CMP --results $GQOUT/results.json --out $OUT/gangqinpu.md"
echo "$OUT/val.md (the decision), $OUT/test.md and $OUT/gangqinpu.md after r1_report"
