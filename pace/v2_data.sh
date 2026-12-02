#!/bin/bash
# v6 data: a larger, balanced classical side, then the models retrained on it, larger ones included
# (on the login node from the repo root, after git pull, with the queue empty).
#   bash pace/v2_data.sh                  # stage 1, fetch (7 jobs: PianoCoRe rows, YouTube, Gangqinpu)
#   STAGE=build bash pace/v2_data.sh      # stage 2, after stage 1: re-transcription, the data rebuilt (4 jobs)
#   STAGE=train bash pace/v2_data.sh      # stage 3, after stage 2: the v6 models and whole pieces (12 jobs)
#   STAGE=pm2s bash pace/v2_data.sh       # stage 3's PM2S arm alone (4 jobs), when stage 3 was submitted
#                                         # without it (pm2s_hos not here then): it joins the queued stage 3
#   STAGE=extend bash pace/v2_data.sh     # stage 3's meter models early stopping ended too soon: on to
#                                         # their last step (2-3 jobs), the whole pieces waiting for them
# AFTER=<Slurm dependency> (e.g. AFTER=afterok:123): every job of the stage that waits for nothing waits for
# that instead, so a stage can be queued behind the one before it (stage 3 behind stage 2's dtrack); the
# stage's checks that the earlier stage finished are then left to the jobs.
# Then pace/v2_btft.sh fine-tunes Beat This! on it (its export takes the downloaded classical
# recordings as real classical audio).
#
# Why: the classical half of every batch came from ~1,100 works and ~550 h (ASAP, 10 PERiScoPe
# performances per work) against ~1,000 h of Gangqinpu, so it was repeated about twice as often, and
# larger models overfit. Now (PianoCoRe metadata, best-aligned, never a Beyer & Dai test work):
#   - PERiScoPe up to 30 performances per work (~10,400 more, 776 h; Transkun V2 already);
#   - ATEPP and GiantMIDI-Piano (~4,700 within the same cap, 390 h, 794 works): their recordings
#     fetched from YouTube (their metadata links them) and re-transcribed with Transkun V2, so every
#     input carries the test-time transcriber's errors; a recording that does not match is dropped;
#   - Aria-MIDI's works none of those has (~220 works, ~1,000 performances at 10 per work, ~63 h):
#     its own transcriptions as they are (no recordings are linked), source aria_real, never given
#     the Transkun-like noise; the runs *_noaria train without them, to see what they bring;
#   - every Gangqinpu training recording (17.6k; 3,000 so far): real tracked beats and real pop audio.
# Not overfitting by work or by performance:
#   - splits stay by work, so a work's performances from every source share its split; the new
#     sources never add to test_periscope (comparable with every earlier result);
#   - at most 30 performances per work over every source, different pianists first;
#   - training weighs every work as one performance (meter --balance piece, labeller --piece-balance),
#     half of every batch classical, half Gangqinpu.
#
# Before (once, on the login node):
#   module load anaconda3 && conda activate dl-proj && pip install yt-dlp
# Space: ~22 GB of ATEPP / GiantMIDI audio, ~50 GB of Gangqinpu recordings, a few GB of PianoCoRe
# rows; the current data/processed is kept as data/processed_pre_v6. Check pace-quota first.
# YouTube may ask PACE's addresses to confirm they are not a bot: the fetch then stops and says so;
# export a cookies.txt from a logged-in browser, copy it here and run with COOKIES=<its path>.
#
# Stage 1 (fetch)                                                                         waits for
#   dtests   the tests (CPU)                                                               -
#   dpc      PianoCoRe rows: periscope_more (PERiScoPe to 30 per work), atepp              dtests (ok)
#            (ATEPP, GiantMIDI-Piano; to 30 per work over all three), aria (Aria-MIDI's new works)
#   dyt1-3   their recordings from YouTube, 3 s apart (three chained jobs; they resume)    dpc (ok), then each other
#   dgq1-2   every Gangqinpu training recording (two chained jobs; they resume)             dtests (ok)
# Stage 2 (build)
#   dtr1-2   the recordings re-transcribed with Transkun V2 (atepp -> atepp_tk; resume)    -
#   drebuild data/processed rebuilt with the extra sources (the old kept), the Gangqinpu    dtr2 (any)
#            data carried over; the data tests
#   dtrack   Beat This! on every Gangqinpu recording (its real beats for the meter model)   drebuild (ok)
# Stage 3 (train)
#   mtests   the tests                                                                      -
#   mnl      nl_v6, nl_v6_noaria (base); mnll: nl_v6_large                                  mtests (ok)
#   mmeter   meter_v6, meter_v6_s1, meter_v6_ne, meter_v6_noaria; mmeterl: meter_v6_large, mtests (ok)
#            meter_v6_large_s1
#   mresume  any not finished: resumed                                                     the four (any)
#   meval    whole pieces, ASAP and Gangqinpu: each v6 labeller on each v6 meter, and     mresume (any)
#            nl_gq_mc + meter_v4_gq (the release) to compare
#   mpmtrack PM2S (the stably retrained pm2s_hos, round 9) on the v6 training data's notes  mtests (ok)
#   mpm      meter_v6_pmhs (the v6 data for PM2S's beats) trained, tuned, evaluated with      mpmtrack (ok)
#            PM2S's beats; mpmres: resumed if not finished                                    mpm (any)
#   mpmeval  whole pieces with PM2S's beats, ASAP and Gangqinpu: nl_v6 + meter_v6_pmhs,       mpmres, mresume (any)
#            nl_v6 + meter_v4_gq_pmhs, the release's labeller + meter_v4_gq_pmhs
#   mfinal   Beyer & Dai's metrics, paired.md                                               meval, mpmeval (any)
# Why the PM2S arm: round 9's pm2s_hos with meter_v4_gq_pmhs beat the release by 2.33 MUSTER on real ASAP
# and 0.33 on Gangqinpu (rounds 11-14's results, docs/experiments.md), the largest gain measured: whether
# the v6 data adds to it is measured beside the Beat This! systems. Left out (with a note) when
# outputs/runs/$PM_RUN/best.pt, configs/beat_noise_pm2s_hos.json or outputs/runs/meter_v4_gq_pmhs/best.pt
# is not here (pm2s_hos was trained on another account: copy those in, then STAGE=pm2s).
# STAGE=pm2s submits only the arm, behind stage 3's jobs still queued (mtests, mresume; by name), and
# makes a pending mfinal wait for it too (scontrol update), so paired.md holds both; with no mfinal
# pending it submits one. With nothing of stage 3 queued it needs the data built and nl_v6 done.
#
# STAGE=extend (2026-12-01: --patience 8 ended four of the six v6 meter models at 22-26k of 80k steps,
# their best a validation spike at 6-10k, while meter_v6_s1 ran on and climbed from ~0.72 to 0.776 at 68k
# as the learning rate came down; every v6 meter recipe is --patience 0 now):
#   mext     meter_v6, _s1, _ne, _noaria: each early-stopped one on to step 80k   mresume, if queued (any)
#            (pace/v2_jobs.sh extend; a run that ran all its steps is left alone), evaluated again
#   mextl    meter_v6_large, _large_s1: the same                                  mresume, if queued (any)
#   mpmext   meter_v6_pmhs the same, then its PM2S evaluation again; only when    mpmres, if queued (any)
#            mpm is running or over (one still pending trains with --patience 0)
# and a pending meval made to wait for mext and mextl too, a pending mpmeval for mpmext (scontrol update).
set -euo pipefail
GPUS=${GPUS:-cuda13}
G=(--gres=gpu:1 "--constraint=$GPUS")
STAGE=${STAGE:-fetch}
PER_WORK=${PER_WORK:-30}
ARIA_PER_WORK=${ARIA_PER_WORK:-10}       # Aria-MIDI's new works: performances per work
PC=data/raw/pianocore
OLD=${OLD:-data/processed_pre_v6}
BD=${BD:-$HOME/scratch/beyer_dai}
COOKIES=${COOKIES:-}
AFTER=${AFTER:-}
PM_RUN=${PM_RUN:-pm2s_hos}
PM_TAG=${PM_TAG:-hos}
case "$STAGE" in fetch|build|train|pm2s|extend) ;; *) echo "STAGE must be fetch, build, train, pm2s or extend, not $STAGE"; exit 1 ;; esac
for f in "$PC/metadata.parquet" "$PC/periscope/selection.parquet" data/processed/vocab.json \
         data/processed/meter/train_gangqinpu.pkl data/raw/gangqinpu; do
  [ -e "$f" ] || { echo "no $f: run the earlier rounds first"; exit 1; }
done
ENV="source pace/common.sh"
JOBS="bash pace/v2_jobs.sh"
n=0
ID=""
submit() {
  local name=$1
  shift
  local dep=() kill=()
  case " $* " in *" --dependency="*) ;; *) [ -n "$AFTER" ] && dep=("--dependency=$AFTER") ;; esac
  # a job needing another to succeed (afterok anywhere in its dependency) is cancelled when that one
  # fails, rather than pending forever
  local a
  for a in "$@" ${dep[@]+"${dep[@]}"}; do
    case $a in --dependency=*afterok:*) kill=(--kill-on-invalid-dep=yes) ;; esac
  done
  ID=$(sbatch --parsable -J "$name" -o "slurm-$name-%j.out" ${kill[@]+"${kill[@]}"} ${dep[@]+"${dep[@]}"} "$@")
  n=$((n + 1))
}
GQOUT=outputs/system_eval_gangqinpu
GQSYS="SYS_ARGS=\"--manifest $GQOUT/manifest.json --out $GQOUT --conditions gangqinpu,gangqinpu_real\""
BDENV="module load anaconda3; eval \"\$(conda shell.bash hook)\"; conda activate bd311; export PYTHONUNBUFFERED=1; cd \"\$SLURM_SUBMIT_DIR\""
SCORE="python scripts/beyer_dai.py score --repo $BD/MIDI2ScoreTransformer --jobs 16 --systems all"
FINAL="source pace/common.sh; python3 scripts/compare_runs.py --quiet; $BDENV; $SCORE; $SCORE --manifest $GQOUT/manifest.json --out $GQOUT --conditions gangqinpu,gangqinpu_real; python3 scripts/compare_systems.py; python3 scripts/compare_systems.py --results $GQOUT/results.json --out $GQOUT/paired.md --ablation ''"
PM_FILES="outputs/runs/$PM_RUN/best.pt configs/beat_noise_pm2s_hos.json outputs/runs/meter_v4_gq_pmhs/best.pt"
pm2s_ready() { local f; for f in $PM_FILES; do [ -f "$f" ] || return 1; done; }
# every job that runs PM2S gets the stably retrained weights and their tag (as pace/v2_round15.sh)
PMENV="$ENV; export PM2S_WEIGHTS=\"\$SLURM_SUBMIT_DIR/outputs/runs/$PM_RUN/best.pt\" PM2S_TAG=$PM_TAG"
# add_dep <a pending job's id> <ids, ":"-joined>: it waits for those to end too (its dependencies still
# waiting kept: "afterany:<id>(unfulfilled),..."; the ones met are dropped)
add_dep() {
  local old
  old=$(scontrol show job "$1" | grep -o 'Dependency=[^ ]*' | cut -d= -f2 | tr ',' '\n' \
        | grep 'unfulfilled' | sed 's/(unfulfilled)//' | paste -sd, - || true)
  scontrol update JobId="$1" Dependency="${old:+$old,}afterany:$2"
}
# the PM2S arm: pm2s_arm <the tracking job's dependency ("" = none)> <jobs the whole pieces also wait for
# (":"-joined, "" = none)> <added to each afterany dependency: ",afterok:<the tests>", or "">; PMEVAL = its
# whole-piece job
pm2s_arm() {
  local first=$1 also=$2 gate=$3 pmres
  submit mpmtrack "${G[@]}" -c 8 --mem=64G -t 8:00:00 ${first:+"--dependency=$first"} --wrap="$PMENV; python scripts/track_meter_data.py --trackers pm2s"
  submit mpm "${G[@]}" -c 16 --mem=128G -t 8:00:00 "--dependency=afterok:$ID"     --wrap="$PMENV; PUBLISH=0 $JOBS meters meter_v6_pmhs && $JOBS trackers meter_v6_pmhs"
  submit mpmres "${G[@]}" -c 16 --mem=128G -t 8:00:00 "--dependency=afterany:$ID$gate" --wrap="$PMENV; PUBLISH=0 $JOBS meters meter_v6_pmhs && $JOBS trackers meter_v6_pmhs"
  pmres=$ID
  echo "PM2S ($PM_RUN) on the v6 data, meter_v6_pmhs trained, tuned, evaluated (resumed if needed): job $pmres"
  PMSPECS="nl_v6+meter_v6_pmhs:tidy,d95,bd,pm,rpm nl_v6+meter_v4_gq_pmhs:tidy,d95,bd,pm,rpm nl_gq_mc+meter_v4_gq_pmhs:tidy,d95,bd,pm,rpm"
  submit mpmeval "${G[@]}" -c 8 --mem=48G -t 8:00:00 "--dependency=afterany:$pmres${also:+:$also}$gate"     --wrap="$PMENV; $JOBS systems $PMSPECS; $GQSYS $JOBS systems $PMSPECS"
  PMEVAL=$ID
  echo "whole pieces with PM2S's beats, ASAP and Gangqinpu: job $PMEVAL"
}

if [ "$STAGE" = fetch ]; then
  submit dtests -c 8 --mem=32G -t 2:00:00 --wrap="$ENV; python -c 'import yt_dlp' || { echo 'pip install yt-dlp'; exit 1; }; python -m tests.test_data_v6 && python -m tests.test_bt && python -m tests.test_preprocessing"
  tests=$ID
  echo "the tests: job $tests"
  submit dpc -c 4 --mem=32G -t 8:00:00 "--dependency=afterok:$tests" --wrap="$ENV; \
python scripts/fetch_pianocore.py --out-name periscope_more --have periscope --per-work 1000 --total-per-work $PER_WORK && \
python scripts/fetch_pianocore.py --source ATEPP,GiantMIDI-Piano --out-name atepp --have periscope,periscope_more --per-work 1000 --total-per-work $PER_WORK && python scripts/fetch_pianocore.py --source Aria-MIDI --out-name aria --have periscope,periscope_more,atepp --new-works-only --per-work $ARIA_PER_WORK"
  pc=$ID
  echo "PianoCoRe rows (PERiScoPe to $PER_WORK per work; ATEPP, GiantMIDI-Piano; Aria-MIDI's new works): job $pc"
  YT="python scripts/fetch_pianocore_audio.py --dir $PC/atepp ${COOKIES:+--cookies $COOKIES}"
  dep="--dependency=afterok:$pc"
  for k in 1 2 3; do
    submit "dyt$k" -c 2 --mem=8G -t 8:00:00 "$dep" --wrap="$ENV; timeout 7.8h $YT || true"
    dep="--dependency=afterany:$ID"
    echo "their recordings from YouTube ($k of 3, resuming): job $ID"
  done
  GQ="python scripts/fetch_gangqinpu_audio.py --train 100000"
  dep="--dependency=afterok:$tests"
  for k in 1 2; do
    submit "dgq$k" -c 2 --mem=8G -t 8:00:00 "$dep" --wrap="$ENV; timeout 7.8h $GQ || true"
    dep="--dependency=afterany:$ID"
    echo "every Gangqinpu training recording ($k of 2, resuming): job $ID"
  done
  echo "($n jobs) then: STAGE=build bash pace/v2_data.sh   (check $PC/atepp/audio/fetch_report.json first)"
  exit 0
fi

if [ "$STAGE" = build ]; then
  [ -f "$PC/atepp/audio/fetch_report.json" ] || { echo "no recordings fetched: stage 1 first"; exit 1; }
  [ -e "$OLD" ] && { echo "$OLD exists (rebuilt before?): move it away or set OLD=<another folder>"; exit 1; }
  RE="python scripts/retranscribe_pianocore.py --dir $PC/atepp --out $PC/atepp_tk"
  submit dtr1 "${G[@]}" -c 8 --mem=48G -t 8:00:00 --wrap="$ENV; timeout 7.8h $RE || true"
  submit dtr2 "${G[@]}" -c 8 --mem=48G -t 8:00:00 "--dependency=afterany:$ID" --wrap="$ENV; $RE"
  tr=$ID
  echo "re-transcribed with Transkun V2 (two chained jobs, resuming): job $tr"
  # as pace/rebuild.sh, with the extra PianoCoRe sources (configs/preprocess.yaml extra_dirs); the
  # Gangqinpu data (built on its own) carried over
  submit drebuild -c 16 --mem=96G -t 8:00:00 "--dependency=afterany:$tr" --wrap="$ENV; set -euo pipefail; \
mv data/processed $OLD; \
python scripts/build_dataset.py --vocab $OLD/vocab.json; \
cp $OLD/feature_stats.json data/processed/feature_stats.json; \
python scripts/build_transcribed.py --asap-split test; \
python scripts/build_transcribed.py --asap-split train --maestro-splits test,validation; \
python scripts/build_transcribed.py --asap-split val --maestro-splits test,validation; \
for s in train_transcribed val_transcribed test_transcribed; do \
  if [ -d $OLD/\$s ] && [ -d data/processed/\$s ]; then cp $OLD/\$s/beats_tracked* data/processed/\$s/ 2>/dev/null || true; fi; \
done; \
for s in train_gangqinpu val_gangqinpu test_gangqinpu; do [ -d $OLD/\$s ] && cp -r $OLD/\$s data/processed/; done; \
python scripts/build_metrical.py --workers 16; \
python scripts/build_beats.py --workers 16 --check; \
python scripts/build_notelabels.py --workers 16; \
python scripts/build_meter_data.py --workers 16 --check; \
cp $OLD/meter/*gangqinpu* $OLD/meter/tracked_* data/processed/meter/ 2>/dev/null || true; \
python -m tests.test_integrity; python -m tests.test_preprocessing; \
python -c \"import json; r = json.load(open('data/processed/report.json')); print(json.dumps(r.get('sizes', r), indent=1)[:3000])\"; \
du -sh data/processed $OLD"
  rb=$ID
  echo "data/processed rebuilt with the extra sources ($OLD kept): job $rb"
  submit dtrack "${G[@]}" -c 8 --mem=48G -t 8:00:00 "--dependency=afterok:$rb" \
    --wrap="$ENV; python scripts/track_meter_data.py --trackers beat_this --splits train"
  echo "Beat This! on every Gangqinpu training recording: job $ID ($n jobs). Then: STAGE=train bash pace/v2_data.sh"
  exit 0
fi

# stage 3's early-stopped meter models on to their last step, joining the stage 3 queued
if [ "$STAGE" = extend ]; then
  ids() { squeue -h -u "$USER" -n "$1" -o %i | paste -sd: -; }
  pend() { squeue -h -u "$USER" -n "$1" -t PENDING -o %i | head -1; }
  for j in mext mextl mpmext; do
    [ -z "$(ids $j)" ] || { echo "$j is queued already: STAGE=extend ran"; exit 1; }
  done
  # after mresume (it evaluates the runs it finds done: never at the same time as their training)
  res=$(ids mresume)
  after=${res:+--dependency=afterany:$res}
  submit mext "${G[@]}" -c 24 --mem=128G -t 8:00:00 ${after:+"$after"} \
    --wrap="$ENV; PUBLISH=0 $JOBS extend meter_v6 meter_v6_s1 meter_v6_ne meter_v6_noaria"
  ext=$ID
  echo "meter_v6, _s1, _ne, _noaria: each early-stopped one on to its last step${res:+ (after mresume, job $res)}: job $ID"
  submit mextl "${G[@]}" -c 16 --mem=128G -t 8:00:00 ${after:+"$after"} \
    --wrap="$ENV; PUBLISH=0 $JOBS extend meter_v6_large meter_v6_large_s1"
  ext="$ext:$ID"
  echo "meter_v6_large, _large_s1 the same: job $ID"
  pm=""
  if [ -n "$(pend mpm)" ]; then
    echo "mpm is pending: meter_v6_pmhs trains with --patience 0 from the start"
  elif [ -n "$(ids mpm)$(ids mpmres)" ] || [ -f outputs/runs/meter_v6_pmhs/status.json ]; then
    r=$(ids mpmres)
    submit mpmext "${G[@]}" -c 16 --mem=128G -t 8:00:00 ${r:+"--dependency=afterany:$r"} \
      --wrap="$PMENV; PUBLISH=0 $JOBS extend meter_v6_pmhs && $JOBS trackers meter_v6_pmhs"
    pm=$ID
    echo "meter_v6_pmhs the same (mpm started with --patience 8), then its PM2S evaluation${r:+ (after mpmres, job $r)}: job $ID"
  fi
  evl=$(pend meval)
  if [ -n "$evl" ]; then
    add_dep "$evl" "$ext"
    echo "meval (job $evl) now also waits for $ext"
  else
    echo "note: no meval pending: once these are done, its whole pieces again (the meval line in pace/v2_data.sh)"
  fi
  pmevl=$(pend mpmeval)
  if [ -n "$pm" ] && [ -n "$pmevl" ]; then
    add_dep "$pmevl" "$pm"
    echo "mpmeval (job $pmevl) now also waits for $pm"
  elif [ -n "$pm" ]; then
    echo "note: no mpmeval pending: once $pm is done, its whole pieces again (pm2s_arm's mpmeval in pace/v2_data.sh)"
  fi
  echo "($n jobs) watch: squeue -u \$USER"
  exit 0
fi

# stage 3's PM2S arm alone, joining the stage 3 already queued
if [ "$STAGE" = pm2s ]; then
  for f in $PM_FILES; do [ -f "$f" ] || { echo "no $f: copy pm2s_hos and meter_v4_gq_pmhs here first"; exit 1; }; done
  ids() { squeue -h -u "$USER" -n "$1" -o %i | paste -sd: -; }
  tests=$(ids mtests); res=$(ids mresume); evl=$(ids meval); fin=$(squeue -h -u "$USER" -n mfinal -t PENDING -o %i | head -1)
  for j in mpmtrack mpm mpmres mpmeval; do
    [ -z "$(ids $j)" ] || { echo "$j is queued already: the PM2S arm was submitted"; exit 1; }
  done
  if [ -n "$tests" ]; then
    first="afterok:$tests"
    gate=",afterok:$tests"   # as in stage 3: nothing runs if the tests fail
    echo "after the tests (job $tests)"
  else
    first="" gate=""   # (AFTER, if set, then)
    if [ -z "$AFTER" ]; then
      [ -e "$OLD" ] || { echo "no $OLD and no mtests queued: stage 2 has not rebuilt the data"; exit 1; }
    fi
  fi
  if [ -z "$res" ] && ! grep -qs '"phase": *"done"' outputs/runs/nl_v6/status.json; then
    echo "no mresume queued and nl_v6 not done: STAGE=train first (the PM2S whole pieces need nl_v6)"
    exit 1
  fi
  pm2s_arm "$first" "$res" "$gate"
  if [ -n "$fin" ]; then
    add_dep "$fin" "$PMEVAL"
    echo "mfinal (job $fin) now also waits for $PMEVAL: $(scontrol show job "$fin" | sed -n 's/.*Dependency=\([^ ]*\).*/\1/p')"
  else
    submit mfinal -c 16 --mem=64G -t 6:00:00 "--dependency=afterany:${evl:+$evl:}$PMEVAL$gate" --wrap="$FINAL"
    echo "Beyer & Dai's metrics, paired comparisons: job $ID"
  fi
  echo "($n jobs) watch: squeue -u \$USER"
  exit 0
fi

# stage 3: the v6 models
# Every job waiting for others to end (afterany) also waits for the tests to pass (",afterok:$tests"):
# when an earlier job fails (drebuild out of space, 2026-11-29), Slurm cancels the jobs that needed it
# to succeed, and the afterany ones would otherwise run anyway, on half-built data.
if [ -z "$AFTER" ]; then
  [ -e "$OLD" ] || { echo "no $OLD: stage 2 has not rebuilt the data"; exit 1; }
else
  echo "the stage's first jobs wait for $AFTER"
fi
submit mtests -c 8 --mem=64G -t 2:00:00 --wrap="$ENV; python -m tests.test_data_v6 && python -m tests.test_meter && python -m tests.test_v2_system && python -m tests.test_chain"
tests=$ID
submit mnl "${G[@]}" -c 16 --mem=96G -t 8:00:00 "--dependency=afterok:$tests" --wrap="$ENV; PUBLISH=0 $JOBS labellers nl_v6 nl_v6_noaria"
a=$ID
submit mnll "${G[@]}" -c 16 --mem=96G -t 8:00:00 "--dependency=afterok:$tests" --wrap="$ENV; PUBLISH=0 $JOBS labellers nl_v6_large"
b=$ID
submit mmeter "${G[@]}" -c 32 --mem=160G -t 8:00:00 "--dependency=afterok:$tests" --wrap="$ENV; PUBLISH=0 $JOBS meters meter_v6 meter_v6_s1 meter_v6_ne meter_v6_noaria"
c=$ID
submit mmeterl "${G[@]}" -c 16 --mem=128G -t 8:00:00 "--dependency=afterok:$tests" --wrap="$ENV; PUBLISH=0 $JOBS meters meter_v6_large meter_v6_large_s1"
d=$ID
echo "nl_v6 / _noaria (job $a), nl_v6_large (job $b), meter_v6 / _s1 / _ne / _noaria (job $c), meter_v6_large / _s1 (job $d)"
gate=",afterok:$tests"
submit mresume "${G[@]}" -c 24 --mem=128G -t 8:00:00 "--dependency=afterany:$a:$b:$c:$d$gate" \
  --wrap="$ENV; PUBLISH=0 $JOBS labellers nl_v6 nl_v6_noaria nl_v6_large; PUBLISH=0 $JOBS meters meter_v6 meter_v6_s1 meter_v6_ne meter_v6_noaria meter_v6_large meter_v6_large_s1"
res=$ID
echo "any not finished: resumed: job $res"
SPECS="nl_gq_mc+meter_v4_gq:tidy,d95,bd,missing"
for nl in nl_v6 nl_v6_large; do
  for m in meter_v4_gq meter_v6 meter_v6_s1 meter_v6_ne meter_v6_large meter_v6_large_s1; do SPECS="$SPECS $nl+$m:tidy,d95,bd"; done
done
SPECS="$SPECS nl_v6_noaria+meter_v6_noaria:tidy,d95,bd"   # the same without Aria-MIDI's works
submit meval "${G[@]}" -c 8 --mem=48G -t 8:00:00 "--dependency=afterany:$res$gate" \
  --wrap="$ENV; $JOBS trackers meter_v6 meter_v6_s1 meter_v6_ne meter_v6_noaria meter_v6_large meter_v6_large_s1; $JOBS systems $SPECS; $GQSYS $JOBS systems $SPECS"
evl=$ID
echo "whole pieces, ASAP and Gangqinpu: job $evl"
ends=$evl
if pm2s_ready; then
  pm2s_arm "afterok:$tests" "$res" "$gate"
  ends="$ends:$PMEVAL"
else
  echo "note: not all of $PM_FILES here: the PM2S arm left out (copy them in, then STAGE=pm2s)"
fi
submit mfinal -c 16 --mem=64G -t 6:00:00 "--dependency=afterany:$ends$gate" --wrap="$FINAL"
echo "Beyer & Dai's metrics, paired comparisons: job $ID ($n jobs)"
echo "watch: squeue -u \$USER"
