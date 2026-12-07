#!/bin/bash
# New attention in the meter model and the labeller, and the two proven rules on the best labeller
# (on the login node from the repo root, after git pull):
#   bash pace/attention2.sh
#
# The grid is where v2 still loses (true beats + a perfect meter model: 8.98 against 10.00 on ASAP recordings), and the
# meter model's attention had never been changed (docs/tried.md). Arms, two seeds each, everything else as the best
# system (nl_gq_tpgs + meter_v4_gq_pmhs on pm2s_hos's beats, tidy, d95):
#   meter_pmhs_s1                 the control's second seed (meter_v4_gq_pmhs is seed 0)
#   meter_pmhs_it, _it_s1         half of each head's rotary pairs over the beat's time in seconds (MeterConfig.rope)
#   meter_pmhs_nx, _nx_s1         each beat attends to its own notes, first two layers (MeterConfig.note_xattn)
#   nl_gq_tpgs_bl, _bl_s1         labeller: two attention layers over the grid's beats halfway up (beat_level)
#   nl_gq_tpgs + _jf + _bd        no training: the short-bar fix and the beat decoding (round 16b: -0.18 / -0.20 on nl_gq)
# Whole pieces on validation (the decision) and on the ASAP and Gangqinpu tests (reported), paired against the same
# seed's control -> outputs/attention2/{val,test,gangqinpu}.md. Nothing is published (PUBLISH=0).
# Cut off by a time limit: run it again once none of its jobs is queued (finished runs are skipped, the rest resume).
set -euo pipefail
BD=${BD:-$HOME/scratch/beyer_dai}
V=outputs/system_eval_val
GQOUT=outputs/system_eval_gangqinpu
OUT=outputs/attention2
for f in "$BD/MIDI2ScoreTF.ckpt" outputs/runs/pm2s_hos/best.pt outputs/runs/meter_v4_gq_pmhs/eval_meter.json \
  outputs/runs/nl_gq_tpgs/best.pt outputs/runs/nl_gq_tpgs_s1/best.pt configs/beat_noise_pm2s_hos.json \
  outputs/system_eval/manifest.json "$GQOUT/manifest.json" "$V/manifest.json" "$V/beats_synth.npz"; do
  [ -s "$f" ] || { echo "no $f: an earlier round makes it (pace/README.md, pace/final_labeller.sh)"; exit 1; }
done
if squeue -u "$USER" -h -o %j | grep -qE '^t2_'; then echo "these jobs are queued or running already"; exit 1; fi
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
chain() {  # name, wrap: three 8-hour jobs one after another (a later one resumes, or finds it done); ID = the last
  local name=$1 wrap=$2 dep=() part
  for part in a b c; do
    submit "${name}${part}" "${G[@]}" -c 16 --mem=96G -t 8:00:00 ${dep[@]+"${dep[@]}"} --wrap="$wrap"
    dep=("--dependency=afterany:$ID")
  done
}
ends=""
METERS0="meter_pmhs_it meter_pmhs_nx"
METERS1="meter_pmhs_s1 meter_pmhs_it_s1 meter_pmhs_nx_s1"
chain t2_m0 "$PMENV; $JOBS meters $METERS0 && $JOBS trackers $METERS0"
ends="$ends:$ID"
chain t2_m1 "$PMENV; $JOBS meters $METERS1 && $JOBS trackers $METERS1"
ends="$ends:$ID"
chain t2_l "source pace/common.sh; $JOBS labellers nl_gq_tpgs_bl nl_gq_tpgs_bl_s1"
ends="$ends:$ID"
submit t2_bd "${G[@]}" -c 8 --mem=48G -t 4:00:00 --wrap="source pace/common.sh; $JOBS beatdecode nl_gq_tpgs nl_gq_tpgs_s1"
ends="$ends:$ID"

O="tidy,d95,pm,rpm,missing"
SPECS=""
for m in meter_pmhs_s1 $METERS0 meter_pmhs_it_s1 meter_pmhs_nx_s1; do
  case $m in *_s1) nl=nl_gq_tpgs_s1 ;; *) nl=nl_gq_tpgs ;; esac
  SPECS="$SPECS $nl+$m:$O"
done
SPECS="$SPECS nl_gq_tpgs_bl+meter_v4_gq_pmhs:$O nl_gq_tpgs_bl_s1+meter_v4_gq_pmhs:$O"
for nl in nl_gq_tpgs nl_gq_tpgs_s1; do
  SPECS="$SPECS $nl+meter_v4_gq_pmhs:tidy,d95,jf,pm,rpm,missing $nl+meter_v4_gq_pmhs:tidy,d95,jf,bd,pm,rpm,missing"
done
submit t2_val "${G[@]}" -c 8 --mem=48G -t 8:00:00 "--dependency=afterany$ends" --wrap="$PMENV; $VALSYS $JOBS systems$SPECS"
v=$ID
submit t2_asap "${G[@]}" -c 8 --mem=48G -t 8:00:00 "--dependency=afterany$ends" --wrap="$PMENV; $JOBS systems$SPECS"
a=$ID
submit t2_gq "${G[@]}" -c 8 --mem=48G -t 8:00:00 "--dependency=afterany$ends" --wrap="$PMENV; $GQSYS $JOBS systems$SPECS"
g=$ID
submit t2_score -c 16 --mem=64G -t 6:00:00 "--dependency=afterany:$v:$a:$g" \
  --wrap="$BDENV; $SCORE --manifest $V/manifest.json --out $V --conditions clean,real; $SCORE; $SCORE --manifest $GQOUT/manifest.json --out $GQOUT --conditions gangqinpu,gangqinpu_real"
S() { echo "v2_${1}_${2}_d95_tidy${3:-}_pm_rpm_hos"; }
P=""
P="$P --pair $(S nl_gq_tpgs_s1 meter_pmhs_s1) $(S nl_gq_tpgs_s1 meter_v4_gq_pmhs)"          # the control's seeds (chance)
P="$P --pair $(S nl_gq_tpgs meter_pmhs_it) $(S nl_gq_tpgs meter_v4_gq_pmhs)"
P="$P --pair $(S nl_gq_tpgs_s1 meter_pmhs_it_s1) $(S nl_gq_tpgs_s1 meter_pmhs_s1)"
P="$P --pair $(S nl_gq_tpgs meter_pmhs_nx) $(S nl_gq_tpgs meter_v4_gq_pmhs)"
P="$P --pair $(S nl_gq_tpgs_s1 meter_pmhs_nx_s1) $(S nl_gq_tpgs_s1 meter_pmhs_s1)"
P="$P --pair $(S nl_gq_tpgs_bl meter_v4_gq_pmhs) $(S nl_gq_tpgs meter_v4_gq_pmhs)"
P="$P --pair $(S nl_gq_tpgs_bl_s1 meter_v4_gq_pmhs) $(S nl_gq_tpgs_s1 meter_v4_gq_pmhs)"
for nl in nl_gq_tpgs nl_gq_tpgs_s1; do
  P="$P --pair $(S $nl meter_v4_gq_pmhs _jf) $(S $nl meter_v4_gq_pmhs)"
  P="$P --pair $(S $nl meter_v4_gq_pmhs _jf_bd) $(S $nl meter_v4_gq_pmhs)"
done
CMP="python scripts/compare_systems.py --ablation ''$P"
submit t2_report -c 2 --mem=8G -t 1:00:00 "--dependency=afterany:$ID" \
  --wrap="source pace/common.sh; $CMP --results $V/results.json --out $OUT/val.md; $CMP --out $OUT/test.md; $CMP --results $GQOUT/results.json --out $OUT/gangqinpu.md"
echo "$OUT/val.md (the decision), $OUT/test.md and $OUT/gangqinpu.md after t2_report"
