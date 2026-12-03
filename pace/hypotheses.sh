#!/bin/bash
# H1-H3 as controlled experiments (on the login node from the repo root, after git pull; 6 jobs):
#   bash pace/hypotheses.sh
#
# One model (Score2Seq, 10M, context notes + metrical head), one step budget, one schedule, two seeds. The
# arms differ in one thing at a time:
#   arm          training data                                        compared     tests
#   hyp_clean    ASAP, clean                                          -
#   hyp_noise    ASAP + synthetic Transkun noise                      - hyp_clean  H1: synthetic noise
#   hyp_real     ASAP + synthetic noise + PERiScoPe (real Transkun)   - hyp_noise  H3: real transcriptions
#   hyp_ctx      hyp_real with half of the contexts corrupted         - hyp_real   H2: imperfect contexts
# (H2 uses synthetic corruption only, not the model's own predictions.)
#   job          what                                                              waits for
#   hlabels      the metrical head's labels, where missing (CPU, minutes)            -
#   h_<arm>      both seeds side by side on one GPU, then evaluated                 hlabels (ok)
#   hreport      outputs/hypotheses/report.md (CPU)                                 the four arms (finished or not)
# A job cut off by its time limit: run this script again once nothing of it is queued. Finished runs are
# skipped, the others resume.
#   GPUS=HX00 bash pace/hypotheses.sh      only H100 / H200 (faster, may queue longer); STEPS, SEEDS likewise
# (TRAIN_ARGS / EVAL_ARGS: extra flags, used by the test to run on a CPU in seconds.)
set -euo pipefail
STEPS=${STEPS:-40000}
SEEDS=${SEEDS:-"0 1"}
ARMS="hyp_clean hyp_noise hyp_real hyp_ctx"

arm_flags() {
  case $1 in
    hyp_clean) echo "--sources asap --no-noise" ;;
    hyp_noise) echo "--sources asap" ;;
    hyp_real) echo "--sources asap+periscope" ;;
    hyp_ctx) echo "--sources asap+periscope --context-noise 0.5" ;;
    *) echo "unknown arm $1" >&2; return 1 ;;
  esac
}

if [ "${1:-}" = run ]; then   # inside a job: one arm, every seed at once
  arm=$2
  mkdir -p outputs/hypotheses
  flags=$(arm_flags "$arm")
  one() {
    local name=${arm}_s$1 resume=""
    [ -f "outputs/runs/$name/last.pt" ] && resume="--resume"
    python scripts/train_model.py --name "$name" --seed "$1" --arch score2seq --context-before 64 \
      --context-after 32 --aux-metrical --epochs 1000 --patience 0 --max-steps "$STEPS" \
      --normal-priority --workers 7 $resume $flags ${TRAIN_ARGS:-} &&
      python scripts/evaluate_pieces.py --run "$name" --normal-priority --only-missing \
        --modes oracle,chained,none,guarded --conditions periscope,real,clean,synthetic ${EVAL_ARGS:-}
  }
  pids=()
  for s in $SEEDS; do
    one "$s" > "outputs/hypotheses/${arm}_s$s.log" 2>&1 &
    pids+=($!)
  done
  bad=0
  for p in "${pids[@]}"; do wait "$p" || bad=1; done
  tail -n 3 outputs/hypotheses/"${arm}"_s*.log
  exit $bad
fi

for f in data/processed/vocab.json data/processed/train/index.npy \
  data/processed/val/index.npy data/processed/test/index.npy data/processed/test_periscope/index.npy \
  data/processed/test_transcribed/index.npy; do
  [ -e "$f" ] || { echo "no $f: build the data first (docs/data.md)"; exit 1; }
done
grep -qm1 '"pianocore"' data/processed/train/meta.jsonl || { echo "no PERiScoPe windows in data/processed/train: H2 and H3 need them (docs/data.md)"; exit 1; }
if squeue -u "$USER" -h -o %j | grep -qE '^(h_hyp_|hreport|htests|hlabels)'; then
  echo "hypothesis jobs are queued or running already: squeue -u \$USER"; exit 1
fi
mkdir -p outputs/hypotheses
export STEPS SEEDS
# the metrical head's labels, where this data build lacks them (minutes; the training job would otherwise align
# every window on the fly)
LABELS="for s in train val val_transcribed; do [ ! -e data/processed/\$s/index.npy ] || [ -e data/processed/\$s/metrical.npy ] || python scripts/build_metrical.py --splits \$s --workers 8 || exit 1; done"
# (tests/test_hypotheses.py is not part of the batch: its CPU trainings took over 20 minutes on a PACE node)
labels=$(sbatch --parsable -J hlabels -o slurm-hlabels-%j.out -c 8 --mem=32G -t 1:00:00 \
  --wrap="source pace/common.sh; export OMP_NUM_THREADS=1; $LABELS; echo labels ready")
echo "metrical labels where missing: job $labels"
ends=""
for arm in $ARMS; do
  id=$(sbatch --parsable -J "h_$arm" -o "slurm-h_$arm-%j.out" --gres=gpu:1 "--constraint=${GPUS:-cuda13}" -c 16 \
    --mem=96G -t 8:00:00 "--dependency=afterok:$labels" --kill-on-invalid-dep=yes \
    --wrap="source pace/common.sh; bash pace/hypotheses.sh run $arm")
  ends="$ends:$id"
  echo "$arm: job $id ($(arm_flags "$arm"))"
done
id=$(sbatch --parsable -J hreport -o slurm-hreport-%j.out -c 8 --mem=32G -t 2:00:00 "--dependency=afterany$ends" \
  --wrap="source pace/common.sh; python scripts/hypotheses_report.py --workers 8")
echo "report: job $id -> outputs/hypotheses/report.md; watch: squeue -u \$USER"
