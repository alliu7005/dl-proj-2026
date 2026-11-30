#!/bin/bash
# v2, sixteenth round, part B: the team's release measured, the candidate against seq2seq (on the
# login node from the repo root, after git pull; 6 jobs; no training):
#   bash pace/v2_round16b.sh
#
# Why: round 15b's two jobs of the team's Hugging Face release (nl_gq_mc_hf + meter_v4_gq, _jf_bd:
# t5asap, t5gq) hung on their first piece until the time limit, and nothing else was measured on
# Gangqinpu after them (the candidate with beat decoding was chained behind the release there). The
# same command run alone (t5debug, outputs/t5debug) scored all 59 clean ASAP pieces in 14 minutes, so
# it is run again: the 59 copied in first, each job under `timeout -s ABRT` with faulthandler on, so
# a hang ends with its stack in the log instead of an empty one.
#   T   the release on ASAP real (clean from t5debug) and on Gangqinpu
#   B   the candidate with beat decoding (nl_gq + meter_v4_gq_pmhs, _jf_bd, PM2S's beats) on Gangqinpu
#   P   round 16's ptr_tsp meter (the time-signature prior helped its accuracy) in the candidate, ASAP
# r6bfinal scores everything (Beyer & Dai's MUSTER) and writes outputs/round16b/report.md: the
# candidate against the release, and against seq2seq given PM2S's beats (sf_c128_gq30_meter_spm_hos,
# round 15's best on real ASAP), paired.
set -euo pipefail
GPUS=${GPUS:-cuda13}
G=(--gres=gpu:1 "--constraint=$GPUS")
BD=${BD:-$HOME/scratch/beyer_dai}
GQOUT=outputs/system_eval_gangqinpu
PM_RUN=${PM_RUN:-pm2s_hos}
PM_TAG=${PM_TAG:-hos}
TEAM=v2_nl_gq_mc_hf_meter_v4_gq_d95_tidy_jf_bd
HANG=${HANG:-6600}   # seconds before a job is stopped with its stack printed (its limit is 2 h)
[ -s "$BD/MIDI2ScoreTF.ckpt" ] || { echo "no $BD/MIDI2ScoreTF.ckpt: bash pace/bd_setup.sh first"; exit 1; }
for f in "outputs/runs/$PM_RUN/best.pt" outputs/runs/nl_gq_mc_hf/best.pt outputs/runs/nl_gq_mc_hf/beat_decode.json \
         outputs/runs/nl_gq/beat_decode.json outputs/runs/meter_v4_gq_pmhs_ptr_tsp/eval_meter.json \
         "$GQOUT/manifest.json" outputs/system_eval/manifest.json; do
  [ -e "$f" ] || { echo "no $f: an earlier round makes it (round 15b: the release's files; round 16: _tsp)"; exit 1; }
done
# t5debug's clean scores of the release, where round 15b left none: the folder and its summary moved over
if [ -f "outputs/t5debug/$TEAM/summary.json" ] && [ ! -e "outputs/system_eval/$TEAM/summary.json" ]; then
  mkdir -p "outputs/system_eval/$TEAM"
  cp -r "outputs/t5debug/$TEAM/." "outputs/system_eval/$TEAM/"
  sed -i.bak "s#outputs/t5debug/#outputs/system_eval/#g" "outputs/system_eval/$TEAM/summary.json"
  rm -f "outputs/system_eval/$TEAM/summary.json.bak"
  echo "outputs/system_eval/$TEAM: t5debug's clean scores copied in"
fi
PMENV="source pace/common.sh; export PM2S_WEIGHTS=\"\$SLURM_SUBMIT_DIR/outputs/runs/$PM_RUN/best.pt\" PM2S_TAG=$PM_TAG"
WATCH="export PYTHONFAULTHANDLER=1; timeout -s ABRT $HANG"
GQARGS="--manifest $GQOUT/manifest.json --out $GQOUT --conditions gangqinpu,gangqinpu_real"
TEAMSYS="python scripts/system_scores.py --v2 nl_gq_mc_hf+meter_v4_gq --delete-above 0.95 --tidy --fix-jumps --beat-decode --only-missing"
CANDBD="python scripts/system_scores.py --v2 nl_gq+meter_v4_gq_pmhs --delete-above 0.95 --tidy --fix-jumps --beat-decode --clean-beats pm2s --real-beats pm2s --only-missing"
BDENV="module load anaconda3; eval \"\$(conda shell.bash hook)\"; conda activate bd311; export PYTHONUNBUFFERED=1; cd \"\$SLURM_SUBMIT_DIR\""
SCORE="python scripts/beyer_dai.py score --repo $BD/MIDI2ScoreTransformer --jobs 16 --systems all"
n=0
ID=""
submit() {
  local name=$1
  shift
  local kill=()
  case " $* " in *" --dependency=afterok:"*) kill=(--kill-on-invalid-dep=yes) ;; esac
  ID=$(sbatch --parsable -J "$name" -o "slurm-$name-%j.out" ${kill[@]+"${kill[@]}"} "$@")
  n=$((n + 1))
}
submit r6btests -c 8 --mem=32G -t 1:00:00 --wrap="source pace/common.sh; python -m tests.test_round16b"
tests=$ID
ends=""
# T and B: each its own job, so one that hangs stops nothing else
submit t6basap "${G[@]}" -c 8 --mem=48G -t 2:00:00 "--dependency=afterok:$tests" --wrap="source pace/common.sh; $WATCH $TEAMSYS"
ends="$ends:$ID"
submit t6bgq "${G[@]}" -c 8 --mem=48G -t 2:00:00 "--dependency=afterok:$tests" --wrap="source pace/common.sh; $WATCH $TEAMSYS $GQARGS"
ends="$ends:$ID"
submit b6bgq "${G[@]}" -c 8 --mem=48G -t 2:00:00 "--dependency=afterok:$tests" --wrap="$PMENV; $WATCH $CANDBD $GQARGS"
ends="$ends:$ID"
# P: ptr_tsp in the candidate (as round 15's m5asap), ASAP
submit p6basap "${G[@]}" -c 8 --mem=48G -t 2:00:00 "--dependency=afterok:$tests" --wrap="$PMENV; $WATCH env PUBLISH=0 bash pace/v2_jobs.sh systems nl_gq+meter_v4_gq_pmhs_ptr_tsp:tidy,d95,jf,pm,rpm,missing"
ends="$ends:$ID"
echo "T, B and P:${ends//:/ }"
submit r6bfinal -c 16 --mem=64G -t 4:00:00 "--dependency=afterany${ends}" --wrap="$BDENV; $SCORE; $SCORE $GQARGS; source pace/common.sh; python3 scripts/round16b_report.py"
echo "outputs/round16b/report.md: job $ID ($n jobs); watch: squeue -u \$USER"
