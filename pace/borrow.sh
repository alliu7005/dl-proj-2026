#!/bin/bash
# Two new ideas built on newer papers, as pilots (on the login node from the repo root, after git pull; 8 jobs).
# Each has three arms: our model as it is, the papers' idea in it, and our extension of that idea:
#   bash pace/borrow.sh
#
#   A  grid-aware attention in the note labeller (nl_gq's recipe, 20k steps, two seeds each):
#        nl_gq_p20k      attention measures distance in seconds
#        nl_gq_tp_p20k   in seconds and semitones (DuET, Zeng & Wang, arXiv 2610.21467)
#        nl_gq_tpg_p20k  ours: in seconds, semitones and place in the metrical grid (beats, bar), which DuET does not
#                        have before its notes are written, and our system does
#      then whole pieces with the final system's grid (meter_v4_gq_pmhs on our PM2S's beats)
#   B  the decoder's own history hidden in training (pace/hypotheses.sh's 10M model, 40k steps, two seeds each):
#        hyp_real  nothing hidden (pace/hypotheses.sh)
#        hist50    half of all tokens (after Beyer & Dai, DuET)
#        metr50    ours: half of the tokens that say where in the bar the model is (time signatures, positions) only,
#                  the ones whose errors are copied from window to window; H2 corrupted them, this hides them
#   job        what                                                             waits for
#   w_train0/1 A's labellers, one seed each (the arms side by side)             hypotheses.sh's report, if queued
#   w_asap/gq  A's whole pieces                                                 w_train0, w_train1 (ok)
#   w_score    Beyer & Dai's metrics                                            w_asap, w_gq (any)
#   w_hist50, w_metr50  B's models, trained and evaluated                       hypotheses.sh's report, if queued
#   w_report   outputs/borrow/report.md                                         all (any)
# Nothing is published. Cut off by a time limit: run it again once nothing of it is queued (it resumes).
set -euo pipefail
STEPS=${STEPS:-40000}
SEEDS=${SEEDS:-"0 1"}

if [ "${1:-}" = hist ]; then   # inside a job: one arm of B, every seed at once
  arm=$2
  case $arm in hist50) kind=all ;; metr50) kind=metrical ;; *) echo "unknown arm $arm"; exit 1 ;; esac
  mkdir -p outputs/borrow
  one() {
    local name=${arm}_s$1 resume=""
    [ -f "outputs/runs/$name/last.pt" ] && resume="--resume"
    python scripts/train_model.py --name "$name" --seed "$1" --arch score2seq --context-before 64 \
      --context-after 32 --aux-metrical --epochs 1000 --patience 0 --max-steps "$STEPS" --normal-priority \
      --workers 7 --sources asap+periscope --history-mask 0.5 --history-mask-kind $kind $resume ${TRAIN_ARGS:-} &&
      python scripts/evaluate_pieces.py --run "$name" --normal-priority --only-missing \
        --modes oracle,chained,none,guarded --conditions periscope,real,clean,synthetic ${EVAL_ARGS:-}
  }
  pids=()
  for s in $SEEDS; do
    one "$s" > "outputs/borrow/${arm}_s$s.log" 2>&1 &
    pids+=($!)
  done
  bad=0
  for p in "${pids[@]}"; do wait "$p" || bad=1; done
  exit $bad
fi

BD=${BD:-$HOME/scratch/beyer_dai}
GQOUT=outputs/system_eval_gangqinpu
for f in "$BD/MIDI2ScoreTF.ckpt" outputs/runs/pm2s_hos/best.pt outputs/runs/meter_v4_gq_pmhs/best.pt \
  data/processed/train/notelabels.npz data/processed/train_gangqinpu/notelabels.npz \
  outputs/system_eval/manifest.json "$GQOUT/manifest.json"; do
  [ -s "$f" ] || { echo "no $f: an earlier round makes it (pace/README.md)"; exit 1; }
done
if squeue -u "$USER" -h -o %j | grep -qE '^w_'; then echo "these jobs are queued or running already"; exit 1; fi
mkdir -p outputs/borrow
export STEPS SEEDS
G=(--gres=gpu:1 "--constraint=${GPUS:-cuda13}")
JOBS="PUBLISH=0 bash pace/v2_jobs.sh"
PMENV="source pace/common.sh; export PM2S_WEIGHTS=\"\$SLURM_SUBMIT_DIR/outputs/runs/pm2s_hos/best.pt\" PM2S_TAG=hos"
GQSYS="SYS_ARGS=\"--manifest $GQOUT/manifest.json --out $GQOUT --conditions gangqinpu,gangqinpu_real\""
BDENV="module load anaconda3; eval \"\$(conda shell.bash hook)\"; conda activate bd311; export PYTHONUNBUFFERED=1; cd \"\$SLURM_SUBMIT_DIR\""
SCORE="python scripts/beyer_dai.py score --repo $BD/MIDI2ScoreTransformer --jobs 16 --systems all"
first=$(squeue -u "$USER" -h -n hreport -o %i | head -n 1)   # H1-H3 go first
after=()
[ -z "$first" ] || after=("--dependency=afterany:$first")
submit() {  # name, sbatch arguments -> ID
  local name=$1
  shift
  ID=$(sbatch --parsable -J "$name" -o "slurm-$name-%j.out" --kill-on-invalid-dep=yes "$@")
  echo "$name: job $ID"
}
submit w_train0 "${G[@]}" -c 24 --mem=128G -t 8:00:00 ${after[@]+"${after[@]}"} --wrap="source pace/common.sh; $JOBS labellers nl_gq_p20k nl_gq_tp_p20k nl_gq_tpg_p20k"
t0=$ID
submit w_train1 "${G[@]}" -c 24 --mem=128G -t 8:00:00 ${after[@]+"${after[@]}"} --wrap="source pace/common.sh; $JOBS labellers nl_gq_p20k_s1 nl_gq_tp_p20k_s1 nl_gq_tpg_p20k_s1"
t1=$ID
SPECS=""
for nl in nl_gq_p20k nl_gq_tp_p20k nl_gq_tpg_p20k nl_gq_p20k_s1 nl_gq_tp_p20k_s1 nl_gq_tpg_p20k_s1; do SPECS="$SPECS $nl+meter_v4_gq_pmhs:tidy,d95,pm,rpm,missing"; done
submit w_asap "${G[@]}" -c 8 --mem=48G -t 6:00:00 "--dependency=afterok:$t0:$t1" --wrap="$PMENV; $JOBS systems$SPECS"
a=$ID
submit w_gq "${G[@]}" -c 8 --mem=48G -t 6:00:00 "--dependency=afterok:$t0:$t1" --wrap="$PMENV; $GQSYS $JOBS systems$SPECS"
g=$ID
submit w_score -c 16 --mem=64G -t 4:00:00 "--dependency=afterany:$a:$g" --wrap="$BDENV; $SCORE; $SCORE --manifest $GQOUT/manifest.json --out $GQOUT --conditions gangqinpu,gangqinpu_real"
ends=$ID
for arm in hist50 metr50; do
  submit "w_$arm" "${G[@]}" -c 16 --mem=96G -t 6:00:00 ${after[@]+"${after[@]}"} --wrap="source pace/common.sh; bash pace/borrow.sh hist $arm"
  ends="$ends:$ID"
done
submit w_report -c 8 --mem=32G -t 2:00:00 "--dependency=afterany:$ends" --wrap="source pace/common.sh; python scripts/borrow_report.py --workers 8"
echo "outputs/borrow/report.md after w_report${first:+ (the GPU jobs wait for H1-H3: hreport, job $first)}"
