#!/bin/bash
# Three attention changes in the Scoreformer, alone and together, against a matched control (on the login node from the
# repo root, after git pull). In this order, each after the report of the one before:
#   bash pace/attention.sh          a0-a4, seed 0, ranked on validation               13 jobs -> outputs/attention/report.md
#   bash pace/attention.sh fill     a5 and a6: a2 and a4 with the beat positions repaired, seed 0    7 jobs -> the same report
#                                   (may be queued while the first stage's last jobs still run)
#   bash pace/attention.sh seeds    a0, the best single change and a6, seeds 1 and 2   14 jobs -> the same report, with a choice
#   bash pace/attention.sh test     the frozen choice and a0 on the test sets           3 jobs -> outputs/attention/test.md
#
#   arm   flag                                          question
#   a0    -                                             the control: can the reference be reproduced?
#   a1    --pitch-bias                                  signed intervals: staff and pitch better?
#   a2    --beat-rope                                   positions in beats: onsets and lengths better?
#   a3    --alignment-bias                              softly local cross-attention: fewer skips, repeats, retries?
#   a4    --pitch-bias --beat-rope --alignment-bias     better than the best single change?
#   a5    --beat-rope --beat-fill                       a2 as meant: in a2 one note in a hole between the tracked beats puts its
#                                                       whole window back to seconds, 61% of the training windows
#   a6    --pitch-bias --beat-rope --beat-fill --alignment-bias    a4 with the same repair
# a5 and a6 take the places of a2 and a4 in the decision (set before any whole-piece score was reported).
#
# Every arm: sf_base_reg_cab_c128's recipe from scratch (its saved config: base size, 128 / 64 context notes, the seven beat
# features, dropout 0.2, weight decay 0.1, lr 2e-4), same data, same seeds. One difference from that run, the same for all
# arms: a fixed $STEPS steps with the cosine schedule ending there (it had 20 epochs with early stopping). So a0 is the
# reference here, and sf_base_reg_cab_c128's published numbers are not.
# Each run has two 8-hour jobs: the second resumes, or only finds everything done. Cut off again: the same command once none
# of these jobs is queued. Nothing is published. STEPS must stay the same for a run's whole life.
set -euo pipefail
STEPS=${STEPS:-60000}
V=outputs/system_eval_val
GQOUT=outputs/system_eval_gangqinpu
RECIPE="--arch scoreformer --size base --dropout 0.2 --weight-decay 0.1 --lr 2e-4 --context-before 128 --context-after 64 --aux-metrical --beats"

arm_flags() {
  case $1 in
    a0) echo "" ;;
    a1) echo "--pitch-bias" ;;
    a2) echo "--beat-rope" ;;
    a3) echo "--alignment-bias" ;;
    a4) echo "--pitch-bias --beat-rope --alignment-bias" ;;
    a5) echo "--beat-rope --beat-fill" ;;
    a6) echo "--pitch-bias --beat-rope --beat-fill --alignment-bias" ;;
    *) echo "unknown arm $1" >&2; return 1 ;;
  esac
}
run_name() { if [ "$2" = 0 ]; then echo "att_$1"; else echo "att_$1_s$2"; fi; }

if [ "${1:-}" = run ]; then   # inside a job: run <arm> <seed>: trained, then its validation pieces decoded
  flags=$(arm_flags "$2")
  name=$(run_name "$2" "$3")
  mkdir -p outputs/attention   # which code and which split each job trained with
  echo "$name $(date +%F_%T) code $(git rev-parse --short HEAD 2>/dev/null || echo unknown) splits $(md5sum data/processed/splits.json 2>/dev/null | cut -c1-12)" >> outputs/attention/revisions.txt
  resume=""
  [ -f "outputs/runs/$name/last.pt" ] && resume="--resume"
  # shellcheck disable=SC2086
  python scripts/train_model.py --name "$name" --seed "$3" --epochs 1000 --patience 0 --max-steps "$STEPS" --normal-priority \
    --workers 7 $RECIPE $flags $resume ${TRAIN_ARGS:-}
  grep -q '"phase": "done"' "outputs/runs/$name/status.json" || { echo "$name: not finished"; exit 1; }
  # shellcheck disable=SC2086
  python scripts/evaluate_pieces.py --run "$name" --normal-priority --only-missing --modes oracle,chained,guarded,meter \
    --conditions val_real ${EVAL_ARGS:-}
  [ -z "${SKIP_PIECES:-}" ] || exit 0
  python scripts/system_scores.py --run "$name" --mode meter --midi-beats synth --manifest $V/manifest.json --out $V \
    --tracked data/processed/val_transcribed --synth-beats $V/beats_synth.npz --only-missing
  exit 0
fi
if [ "${1:-}" = pieces ]; then   # inside a job: pieces <run>...: the test pieces
  shift
  bad=0
  for name in "$@"; do
    python scripts/system_scores.py --run "$name" --mode meter --midi-beats synth --only-missing || bad=1
    python scripts/system_scores.py --run "$name" --mode meter --midi-beats synth --manifest $GQOUT/manifest.json --out $GQOUT \
      --conditions gangqinpu,gangqinpu_real --only-missing || bad=1
  done
  exit $bad
fi

STAGE=${1:-screen}
BD=${BD:-$HOME/scratch/beyer_dai}
need() { [ -s "$1" ] || { echo "no $1: $2"; exit 1; }; }
need "$BD/MIDI2ScoreTF.ckpt" "bash pace/bd_setup.sh"
for s in train val; do
  need "data/processed/$s/index.npy" "build the data first (docs/data.md)"
  need "data/processed/$s/beats_gt.npz" "python scripts/build_beats.py"
done
for s in train_transcribed val_transcribed; do
  need "data/processed/$s/index.npy" "pace/real_asap.sh"
  need "data/processed/$s/beats_tracked.npz" "pace/beats.sh"
done
need data/processed/val_transcribed/report.json "pace/real_asap.sh"
need configs/beat_noise.json "git pull"
queue=$(squeue -u "$USER" -h -o "%j %i")
block='^a_(prep|a[0-6]|test|score|report)'
[ "$STAGE" != fill ] || block='^a_(prep|a[56]|test)'
if grep -qE "$block" <<< "$queue"; then echo "these jobs are queued or running already"; exit 1; fi
mkdir -p outputs/attention
export STEPS
G=(--gres=gpu:1 "--constraint=${GPUS:-cuda13}")
BDENV="module load anaconda3; eval \"\$(conda shell.bash hook)\"; conda activate bd311; export PYTHONUNBUFFERED=1; cd \"\$SLURM_SUBMIT_DIR\""
SCORE="python scripts/beyer_dai.py score --repo $BD/MIDI2ScoreTransformer --jobs 16 --systems all"
submit() {  # name, sbatch arguments -> ID
  local name=$1
  shift
  ID=$(sbatch --parsable -J "$name" -o "slurm-$name-%j.out" --kill-on-invalid-dep=yes "$@")
  echo "$name: job $ID"
}
trained() {  # arm, seed: its two jobs after $prep; adds the last one to $ends
  local job="a_$1_s$2"
  submit "$job" "${G[@]}" -c 8 --mem=64G -t 8:00:00 ${prep:+"--dependency=afterok:$prep"} --wrap="source pace/common.sh; bash pace/attention.sh run $1 $2"
  submit "${job}b" "${G[@]}" -c 8 --mem=64G -t 8:00:00 "--dependency=afterany:$ID" --wrap="source pace/common.sh; bash pace/attention.sh run $1 $2"
  ends="$ends:$ID"
}
report() {  # the validation pieces scored, the report
  submit a_score -c 16 --mem=64G -t 6:00:00 "--dependency=afterany$ends" --wrap="$BDENV; $SCORE --manifest $V/manifest.json --out $V --conditions clean,real"
  submit a_report -c 4 --mem=32G -t 1:00:00 "--dependency=afterany:$ID" --wrap="source pace/common.sh; python scripts/attention_report.py"
  echo "outputs/attention/report.md after a_report"
}
prep="" ends=""
prepare() {  # the tests, the labels and the validation inputs (made once)
  LABELS="for s in train val train_transcribed val_transcribed; do [ -e data/processed/\$s/metrical.npy ] || python scripts/build_metrical.py --splits \$s --workers 8 || exit 1; done"
  INPUTS="[ -s $V/manifest.json ] || python scripts/system_inputs.py --split val --out $V || exit 1; [ -s $V/beats_synth.npz ] || python scripts/synth_beats.py --manifest $V/manifest.json --out $V/beats_synth.npz --gt data/processed/val --real data/processed/val_transcribed || exit 1"
  submit a_prep "${G[@]}" -c 8 --mem=64G -t 6:00:00 --wrap="source pace/common.sh; python -m tests.test_scoreformer && python -m tests.test_beats && python -m tests.test_decoding && python -m tests.test_pipeline && python -m tests.test_context_notes && python -m tests.test_training_stop && python -m tests.test_attention || exit 1; $LABELS; $INPUTS"
  prep=$ID
}
case $STAGE in
  screen)
    prepare
    for a in a0 a1 a2 a3 a4; do trained $a 0; done
    report ;;
  fill)
    prepare
    for a in a5 a6; do trained $a 0; done
    # the first stage's jobs still in the queue write the same score files: scored after them
    ends="$ends$(awk '/^a_/ {printf ":%s", $2}' <<< "$queue")"
    report ;;
  seeds)
    need outputs/attention/best_single_fill "bash pace/attention.sh and bash pace/attention.sh fill, and their report, first"
    best=$(cat outputs/attention/best_single_fill)
    for a in a0 "$best" a6; do for s in 1 2; do trained "$a" $s; done; done
    report ;;
  test)
    need outputs/attention/choice "bash pace/attention.sh seeds, and its report, first"
    need outputs/system_eval/manifest.json "pace/system_eval.sh"
    need $GQOUT/manifest.json "pace/v2_gqlabel.sh"
    runs=""
    for a in $(printf 'a0\n%s\n' "$(cat outputs/attention/choice)" | sort -u); do for s in 0 1 2; do runs="$runs $(run_name "$a" $s)"; done; done
    submit a_test "${G[@]}" -c 8 --mem=48G -t 8:00:00 --wrap="source pace/common.sh; bash pace/attention.sh pieces$runs"
    submit a_score -c 16 --mem=64G -t 6:00:00 "--dependency=afterany:$ID" --wrap="$BDENV; $SCORE; $SCORE --manifest $GQOUT/manifest.json --out $GQOUT --conditions gangqinpu,gangqinpu_real"
    submit a_report -c 4 --mem=32G -t 1:00:00 "--dependency=afterany:$ID" --wrap="source pace/common.sh; python scripts/attention_report.py --test"
    echo "outputs/attention/test.md after a_report" ;;
  *) echo "screen (default), fill, seeds or test, not $STAGE"; exit 1 ;;
esac
