#!/bin/bash
# NoteBeats, a new beat tracker on notes, against our PM2S (on the login node from the repo root, after git pull; 8-10 jobs):
#   bash pace/note_beats.sh
#
# On fake performances of 24 pop scores, perfect beats take the system from 55% to 86% of the notes in the right place: the beat
# tracker is what to change. NoteBeats (src/note_beats.py) is a transformer that sees 2,048 notes at once (PM2S is trained on 500),
# with one search over the whole piece for the beats.
#   nb_base, nb_base_s1   PM2S's training data and augmentation: the architecture alone, two seeds
#   nb_pop, nb_pop_s1     + swing and anticipated chords made from the same data, pop recordings drawn twice as often
#   nb_syn                + a quarter of the samples from PDMX scores rendered as performances: more songs. Needs the scores
#                         (python scripts/fetch_pdmx.py --max 20000, on the login node); skipped without them
# Then outputs/note_beats/report.md: beats on the test splits, and whole pieces with the best run's (chosen on validation).
# Jobs: n_tests, n_base, n_pop, n_synth, n_syn, n_beats, n_asap, n_gq, n_score, n_report. Nothing is published. Cut off by a time
# limit: run it again once none of them is queued (finished runs are skipped, others resume). It does not wait for w_* / y_*.
set -euo pipefail
BD=${BD:-$HOME/scratch/beyer_dai}
PDMX=${PDMX:-data/raw/pdmx/mxl}
N_SCORES=${N_SCORES:-12000}
GQOUT=outputs/system_eval_gangqinpu
SYN=data/processed/pdmx
for f in "$BD/MIDI2ScoreTF.ckpt" outputs/runs/pm2s_hos/best.pt outputs/runs/meter_v4_gq_pmhs/best.pt outputs/runs/nl_gq/best.pt \
  data/processed/meter/train.pkl data/processed/meter/train_periscope.pkl data/processed/meter/train_gangqinpu.pkl \
  data/processed/meter/val_gangqinpu.pkl data/processed/meter/test_gangqinpu.pkl outputs/system_eval/manifest.json "$GQOUT/manifest.json"; do
  [ -s "$f" ] || { echo "no $f: an earlier round makes it (pace/README.md)"; exit 1; }
done
if squeue -u "$USER" -h -o %j | grep -qE '^n_(tests|base|pop|synth|syn|beats|asap|gq|score|report)$'; then echo "these jobs are queued or running already"; exit 1; fi
mkdir -p outputs/note_beats
G=(--gres=gpu:1 "--constraint=${GPUS:-cuda13}")
JOBS="PUBLISH=0 bash pace/v2_jobs.sh"
GQSYS="SYS_ARGS=\"--manifest $GQOUT/manifest.json --out $GQOUT --conditions gangqinpu,gangqinpu_real\""
BDENV="module load anaconda3; eval \"\$(conda shell.bash hook)\"; conda activate bd311; export PYTHONUNBUFFERED=1; cd \"\$SLURM_SUBMIT_DIR\""
SCORE="python scripts/beyer_dai.py score --repo $BD/MIDI2ScoreTransformer --jobs 16 --systems all"
submit() {  # name, sbatch arguments -> ID
  local name=$1
  shift
  ID=$(sbatch --parsable -J "$name" -o "slurm-$name-%j.out" --kill-on-invalid-dep=yes "$@")
  echo "$name: job $ID"
}
train() {  # hours for this run, run, train_note_beats.py arguments -> a command: nothing if the run is done
  local hours=$1 run=$2
  shift 2
  echo "grep -q '\"phase\": \"done\"' outputs/runs/$run/status.json 2>/dev/null || python scripts/train_note_beats.py --name $run --resume --max-hours $hours --workers 10 --normal-priority $*"
}
submit n_tests -c 8 --mem=32G -t 1:00:00 --wrap="source pace/common.sh; python -m tests.test_note_beats && python -m tests.test_pm2s && python -m tests.test_pm2s_train"
tests=$ID
submit n_base "${G[@]}" -c 12 --mem=128G -t 8:00:00 "--dependency=afterok:$tests" --wrap="source pace/common.sh; $(train 3.5 nb_base); $(train 3.5 nb_base_s1 --seed 1)"
after=$ID
submit n_pop "${G[@]}" -c 12 --mem=128G -t 8:00:00 "--dependency=afterok:$tests" --wrap="source pace/common.sh; $(train 3.5 nb_pop --pop); $(train 3.5 nb_pop_s1 --pop --seed 1)"
after=$after:$ID
RUNS="nb_base nb_base_s1 nb_pop nb_pop_s1"
dep=$tests
if [ ! -s "$SYN/meter/filter_report.json" ] && [ -n "$(ls "$PDMX" 2>/dev/null | head -n 1)" ]; then
  submit n_synth -c 24 --mem=128G -t 8:00:00 "--dependency=afterok:$tests" --wrap="source pace/common.sh; export OMP_NUM_THREADS=1; python scripts/build_synthetic_meter.py --scores $PDMX --max $N_SCORES --data $SYN --workers 24 && python scripts/filter_synthetic.py --synthetic $SYN --workers 24"
  dep=$ID
fi
if [ "$dep" != "$tests" ] || [ -s "$SYN/meter/filter_report.json" ]; then
  submit n_syn "${G[@]}" -c 12 --mem=128G -t 8:00:00 "--dependency=afterok:$dep" --wrap="source pace/common.sh; $(train 7 nb_syn --pop --synthetic 0.25 --synthetic-data $SYN)"
  after=$after:$ID
  RUNS="$RUNS nb_syn"
else
  echo "no scores in $PDMX: nb_syn skipped (python scripts/fetch_pdmx.py --max 20000 on the login node, then this again)"
fi
submit n_beats "${G[@]}" -c 16 --mem=96G -t 6:00:00 "--dependency=afterany:$after" --wrap="source pace/common.sh; export OMP_NUM_THREADS=1; python scripts/note_beats_report.py beats --runs $RUNS --workers 15"
b=$ID
# whole pieces: PM2S's beats, then the pick's (its weights and tag are known once n_beats is done)
SPEC="systems nl_gq+meter_v4_gq_pmhs:tidy,d95,pm,rpm,missing"
OLD="export PM2S_WEIGHTS=\"\$SLURM_SUBMIT_DIR/outputs/runs/pm2s_hos/best.pt\" PM2S_TAG=hos"
NEW="run=\$(cat outputs/note_beats/pick) || exit 1; export PM2S_WEIGHTS=\"\$SLURM_SUBMIT_DIR/outputs/runs/\$run/best.pt\" PM2S_TAG=\${run//_/}"
submit n_asap "${G[@]}" -c 8 --mem=48G -t 6:00:00 "--dependency=afterok:$b" --wrap="source pace/common.sh; $OLD; $JOBS $SPEC; $NEW; $JOBS $SPEC"
a=$ID
submit n_gq "${G[@]}" -c 8 --mem=48G -t 6:00:00 "--dependency=afterok:$b" --wrap="source pace/common.sh; $OLD; $GQSYS $JOBS $SPEC; $NEW; $GQSYS $JOBS $SPEC"
g=$ID
submit n_score -c 16 --mem=64G -t 4:00:00 "--dependency=afterany:$a:$g" --wrap="$BDENV; $SCORE; $SCORE --manifest $GQOUT/manifest.json --out $GQOUT --conditions gangqinpu,gangqinpu_real"
submit n_report -c 2 --mem=16G -t 1:00:00 "--dependency=afterany:$ID" --wrap="source pace/common.sh; python scripts/note_beats_report.py pieces"
echo "outputs/note_beats/beats.md after n_beats, outputs/note_beats/report.md after n_report"
