#!/bin/bash
# Roadmap phases 2, 4, 5 and the predicted-grid training (on the login node from the repo root, after git pull):
#   bash pace/roadmap2.sh
#
# Phase 2, the component oracle study (scripts/oracle_study.py): the best labeller (nl_gq_tpgs) with one part of its
#   output replaced by the truth at a time (keep, onset, length, onset+length, staff, flags, missing chord tones, all),
#   on validation (classical clean / transcribed, Gangqinpu) and the ASAP test, on the true grid and on the system's
#   (meter_v4_gq_pmhs on pm2s_hos's beats) -> outputs/oracle_study/report.md. Window metrics: where the error is.
# Phase 4, onsets and lengths together (src/structure.py):
#   _jd                     joint decoding on the best labeller, no training: a length may now move an onset
#   nl_gq_tpgs_rel, _s1     + same-onset attention (which notes are one written event), used by the joint decoding
# Phase 5, missing chord tones: nl_gq_tpgs_cp, _s1 (--completion 12), added above p 0.95 / 0.9 / 0.8 (_cp95 ...)
# Predicted grids: two meter models each without half of the pieces (meter_oof0, _oof1), their out-of-fold grids of
#   the training performances (scripts/oof_grids.py), and nl_gq_tpgs_oof, _s1 trained on them for half of the windows,
#   the labels mapped into the grid (src/structure.py relabel_on_grid): meter errors in training, not only timing.
# Grid oracle (scripts/grid_oracle.py), after roadmap1's scoring: the best of its grids per performance, chosen with
#   the truth: the most a learned grid selector could gain.
# Whole pieces with the short-bar fix and beat decoding (_jf_bd) on validation (the decision), ASAP and Gangqinpu,
# paired against nl_gq_tpgs on the same seed -> outputs/roadmap2/{val,test,gangqinpu}.md.
# Cut off by a time limit: run it again once none of its jobs is queued (finished runs are skipped, the rest resume).
set -euo pipefail
BD=${BD:-$HOME/scratch/beyer_dai}
V=outputs/system_eval_val
GQOUT=outputs/system_eval_gangqinpu
OUT=outputs/roadmap2
OOF=data/processed/meter/oof_grids.pkl
for f in "$BD/MIDI2ScoreTF.ckpt" outputs/runs/pm2s_hos/best.pt outputs/runs/meter_v4_gq_pmhs/grids_clean_pm2s_hos.pkl \
  outputs/runs/nl_gq_tpgs/best.pt outputs/runs/nl_gq_tpgs_s1/best.pt outputs/runs/nl_gq_tpgs/beat_decode.json \
  configs/beat_noise_pm2s_hos.json outputs/system_eval/manifest.json "$GQOUT/manifest.json" "$V/manifest.json"; do
  [ -s "$f" ] || { echo "no $f: an earlier round makes it (pace/README.md, pace/attention2.sh)"; exit 1; }
done
STAGE=${STAGE:-all}   # all; systems_a: only the r2_*_a system jobs again, then the scoring and the report
case "$STAGE" in all|systems_a) ;; *) echo "STAGE must be all or systems_a"; exit 1 ;; esac
if [ "$STAGE" = all ] && squeue -u "$USER" -h -o %j | grep -qE '^r2_'; then echo "these jobs are queued or running already"; exit 1; fi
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
chain() {  # name, wrap: two 8-hour jobs one after another (the second resumes, or finds it done); ID = the last
  local name=$1 wrap=$2 dep=() part
  for part in a b; do
    submit "${name}${part}" "${G[@]}" -c 16 --mem=96G -t 8:00:00 ${dep[@]+"${dep[@]}"} --wrap="$wrap"
    dep=("--dependency=afterany:$ID")
  done
}

ends=""
if [ "$STAGE" = all ]; then
# phase 2: the oracle study (no training)
OS="python scripts/oracle_study.py --run nl_gq_tpgs"
submit r2_oracle "${G[@]}" -c 8 --mem=64G -t 8:00:00 --wrap="$PMENV; $OS --conditions val,val_real,val_gq && $OS --conditions clean,real && $OS --conditions clean,real --grid meter:meter_v4_gq_pmhs@pm2s_hos; $OS report"

# training: the relation and chord-tone labellers; the fold meter models, their grids and the labellers trained on them
chain r2_rel "source pace/common.sh; $JOBS labellers nl_gq_tpgs_rel nl_gq_tpgs_rel_s1 && $JOBS beatdecode nl_gq_tpgs_rel nl_gq_tpgs_rel_s1"
ends="$ends:$ID"
chain r2_cp "source pace/common.sh; $JOBS labellers nl_gq_tpgs_cp nl_gq_tpgs_cp_s1 && $JOBS beatdecode nl_gq_tpgs_cp nl_gq_tpgs_cp_s1"
ends="$ends:$ID"
OOFGRIDS="[ -s $OOF ] || python scripts/oof_grids.py --runs meter_oof0,meter_oof1 --out $OOF"
chain r2_oof "$PMENV; $JOBS meters meter_oof0 meter_oof1 && $OOFGRIDS && $JOBS labellers nl_gq_tpgs_oof nl_gq_tpgs_oof_s1 && $JOBS beatdecode nl_gq_tpgs_oof nl_gq_tpgs_oof_s1"
ends="$ends:$ID"
fi

M=meter_v4_gq_pmhs
J="tidy,d95,jf,bd,pm,rpm,missing"
SA=" nl_gq_tpgs+$M:tidy,d95,jf,bd,jd,pm,rpm,missing nl_gq_tpgs_s1+$M:tidy,d95,jf,bd,jd,pm,rpm,missing"
for nl in nl_gq_tpgs_rel nl_gq_tpgs_rel_s1; do SA="$SA $nl+$M:$J $nl+$M:tidy,d95,jf,bd,jd,pm,rpm,missing"; done
SB=""
for nl in nl_gq_tpgs_cp nl_gq_tpgs_cp_s1; do
  SB="$SB $nl+$M:$J"
  for c in 95 90 80; do SB="$SB $nl+$M:tidy,d95,jf,bd,cp$c,pm,rpm,missing"; done
done
for nl in nl_gq_tpgs_oof nl_gq_tpgs_oof_s1; do SB="$SB $nl+$M:$J"; done
ids=""
DEP=${ends:+"--dependency=afterany$ends"}
for set in val asap gq; do
  case $set in val) A="$VALSYS " ;; asap) A="" ;; gq) A="$GQSYS " ;; esac
  old=$(squeue -u "$USER" -h -o "%i %j" | awk -v n="r2_${set}_a" '$2 == n {print $1; exit}')
  if [ "$STAGE" = systems_a ] && [ -n "$old" ]; then ID=$old; echo "r2_${set}_a $ID already queued"
  else submit "r2_${set}_a" "${G[@]}" -c 8 --mem=48G -t 8:00:00 ${DEP:+"$DEP"} --wrap="$PMENV; $A$JOBS systems$SA"; fi
  ids="$ids:$ID"
  if [ "$STAGE" = all ]; then
    submit "r2_${set}_b" "${G[@]}" -c 8 --mem=48G -t 8:00:00 ${DEP:+"$DEP"} --wrap="$PMENV; $A$JOBS systems$SB"
    ids="$ids:$ID"
  fi
done
if [ "$STAGE" = systems_a ]; then   # and after the _b jobs still queued or running
  for j in $(squeue -u "$USER" -h -o "%i %j" | awk '$2 ~ /^r2_(val|asap|gq)_b$/ {print $1}'); do ids="$ids:$j"; done
fi
submit r2_score -c 16 --mem=64G -t 6:00:00 "--dependency=afterany$ids" \
  --wrap="$BDENV; $SCORE --manifest $V/manifest.json --out $V --conditions clean,real; $SCORE; $SCORE --manifest $GQOUT/manifest.json --out $GQOUT --conditions gangqinpu,gangqinpu_real"
S() { echo "v2_${1}_${M}_d95_tidy_jf_bd${2:-}_pm_rpm_hos"; }
P=""
for s in "" _s1; do
  base=$(S nl_gq_tpgs$s)
  P="$P --pair $(S nl_gq_tpgs$s _jd) $base"                                                   # joint decoding
  P="$P --pair $(S nl_gq_tpgs_rel$s) $base --pair $(S nl_gq_tpgs_rel$s _jd) $base"             # same-onset attention
  P="$P --pair $(S nl_gq_tpgs_cp$s) $base"                                                    # the chord-tone head's training alone
  for c in 95 90 80; do P="$P --pair $(S nl_gq_tpgs_cp$s _cp$c) $(S nl_gq_tpgs_cp$s)"; done      # tones added
  P="$P --pair $(S nl_gq_tpgs_oof$s) $base"                                                   # predicted grids in training
done
CMP="python scripts/compare_systems.py --ablation ''$P"
submit r2_report -c 2 --mem=8G -t 1:00:00 "--dependency=afterany:$ID" \
  --wrap="source pace/common.sh; $CMP --results $V/results.json --out $OUT/val.md; $CMP --out $OUT/test.md; $CMP --results $GQOUT/results.json --out $OUT/gangqinpu.md"

[ "$STAGE" = all ] || { echo "$OUT/val.md, test.md, gangqinpu.md after r2_report"; exit 0; }
# the grid oracle over roadmap1's grids (meter seeds, NoteBeats), once its scoring is done
R1=$(squeue -u "$USER" -h -o "%i %j" | awk '$2 == "r1_score" {print $1}')
GB="v2_nl_gq_tpgs_meter_v4_gq_pmhs_d95_tidy_jf_bd_pm_rpm_hos"
GC=""
for m in meter_pmhs_s1 meter_pmhs_s2 meter_pmhs_s3; do GC="$GC v2_nl_gq_tpgs_${m}_d95_tidy_jf_bd_pm_rpm_hos"; done
GC="$GC v2_nl_gq_tpgs_meter_nbhs_d95_tidy_jf_bd_pm_rpm_nbbase v2_nl_gq_tpgs_meter_nbhs_s1_d95_tidy_jf_bd_pm_rpm_nbbase v2_nl_gq_tpgs_meter_v4_gq_pmhs_d95_tidy_jf_bd_pm_rpm_nbbase"
GO="python scripts/grid_oracle.py --base $GB --cands$GC"
submit r2_gridoracle -c 2 --mem=8G -t 1:00:00 ${R1:+"--dependency=afterany:$R1"} \
  --wrap="source pace/common.sh; $GO --results $V/results.json --out $OUT/grid_oracle_val.md; $GO --out $OUT/grid_oracle_test.md; $GO --results $GQOUT/results.json --out $OUT/grid_oracle_gangqinpu.md"
echo "outputs/oracle_study/report.md after r2_oracle; $OUT/val.md (the decision), test.md, gangqinpu.md after r2_report; $OUT/grid_oracle_*.md after roadmap1"
