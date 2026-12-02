# Repo layout: every file

What each file does. [README](../README.md) has the short map.


```
configs/preprocess.yaml          all preprocessing settings
configs/splits/beyer_dai.json    Beyer & Dai split + exclusions
src/preprocessing/
  performance.py   MIDI notes + sustain pedal, beat-grid time maps
  score.py         MusicXML -> measures -> target tokens
  segment.py       bar alignment, windowing, quality filters
  split.py         composition-level splits
  vocab.py         grammar + data vocabulary, loss weights
  noise.py         transcription-error injection
  store.py         memory-mapped on-disk format
  detokenize.py    tokens -> MusicXML
src/baselines/note_features.py   per-note context features (XGBoost detector / quantizer)
src/baselines/quantize.py        Baseline 1: beat-snap quantizer
src/baselines/xgb_quantizer.py   Baseline 2: beat-snap + per-note XGBoost
src/eval/metrics.py              shared window-level metrics
src/model.py                     Score2Seq: first small encoder-decoder transformer
src/scoreformer.py               Scoreformer: main model (time-rotary encoder), checkpoint loading
src/dataset.py     PyTorch Dataset / sampler / collate, context noise (ContextNoise)
src/decoding.py                  chained / guarded / meter decoding of whole pieces (evaluation and demo)
src/metrical.py                  per-note downbeat / beat-phase labels (alignment) and the aux loss
scripts/build_metrical.py        precompute the metrical labels of every split (once per data build)
src/pipeline.py                  audio / MIDI -> MusicXML: ScorePipeline (seq2seq, window by window), V2Pipeline (grid + labeller)
src/timing.py                    the timing check: a triplet-written note played on a straight eighth / sixteenth written there (quarter-beat meters, clear timing only); check_beats: a whole beat played straight written straight
src/playback.py                  the score MIDI plays grace notes (just before their beat) and rolled chords (spread upwards) as written: music21's MIDI export does not
src/beat_decode.py               beat-level decoding of the labeller's splits of the quarter: its probabilities + the timing, one family per beat (tuned per labeller: beat_decode.json)
src/readable.py                  the readability rules: bars the meter decoder stretched with a jump shortened (fix_jumps), 16th rests closed / overlaps trimmed (readable_lengths), stems by voice and the other voices' rests hidden (stem_voices)
src/glissando.py                 glissandos: found in the notes (fast one-way runs on one key colour), their two ends in the score, the gliss. line, the swept notes in the score MIDI
src/synth.py                     MIDI -> audio (additive piano), so Beat This! can track a MIDI input
src/tempo.py                     the score's tempo from the grid: tempo marks and rit. / accel. / a tempo printed, the score MIDI played at them
src/render.py                    performances -> audio with a sampled piano (FluidSynth + SoundFonts), for the beat tracker
src/bt_compat.py                 Beat This! 1.1.0 on numpy 2.5: the private .npy header helpers its spectrogram reader calls, put back
src/bt_models.py                 our Beat This! model sets: folds by piece, the model that never heard a piece (cross-fitting)
src/bt_multitask.py              the multi-task Beat This!: a time-signature head per frame (trained, then dropped), its targets and dataset
src/release.py                   the released models (models/), their settings, where the demo and the CLI find them
scripts/export_models.py         the release from the training runs: no optimizer state, the right vocabulary, manifest + sha256, load check
scripts/check_env.py             loads each package the demo needs in its own process: what is missing, failing, or blocked by Windows' Application Control (Smart App Control), with the blocked paths
scripts/download_models.py       the release from the Hugging Face model repo -> models/, checked against its manifest; update(): the demo's pull of a newer default
scripts/publish_model.py         a finished run -> the Hugging Face repo (runs/<run>/; its folder's default when it scores at least as well); pace/v2_jobs.sh calls it
demo/app.py, demo/static/        web demo (FastAPI + one HTML page); scripts/audio_to_score.py: CLI
scripts/train_model.py           train either model; scripts/evaluate_pieces.py: oracle/chained/none
src/eval/plan.py                 evaluation options and mode names; what a run's results still lack
src/beats.py                     beats: ground-truth grid, per-note features, tracker errors (BeatNoise)
scripts/build_beats.py           ground-truth beats per performance -> <split>/beats_gt.npz
scripts/track_beats.py           Beat This! on the MAESTRO audio (held-out folds) -> beats_tracked.npz
scripts/fit_beat_noise.py        tracker vs ground truth -> configs/beat_noise.json
scripts/compare_runs.py          tables of every evaluated run -> outputs/compare/{summary,margins}.md, results.csv
scripts/compare_systems.py       whole-piece systems paired by performance, bootstrap over pieces -> outputs/system_eval/paired.md
scripts/level_experiments.py     which evidence outside the decoder picks a piece's note-value level (priors, labeller confidence)
scripts/system_inputs.py         whole-piece test inputs (clean MIDI, cut Transkun transcriptions) + references
scripts/system_scores.py         our pipelines on them (seq2seq or v2) -> one MusicXML per performance
scripts/synth_beats.py           Beat This! on the clean test MIDI rendered to audio (held-out folds) -> beats_synth.npz
scripts/rescore.py               metrics added since an evaluation, from its saved predictions (onset-scale F1; results on the old targets re-scored)
scripts/beyer_dai.py             Baseline 3: Beyer & Dai's model (predict) and their metrics for every system (score)
src/notelabels.py                v2: per-note score labels, tie-aware rendering back to tokens, grid features
src/labeller.py                  v2: the note labeller (Scoreformer encoder + per-note heads), prediction -> tokens
scripts/build_notelabels.py      v2: labels + true grids per split -> <split>/notelabels.npz
scripts/label_ceiling.py         v2: every window rendered from its true labels (the labeller's ceiling)
scripts/train_labeller.py        v2: train the note labeller
scripts/eval_labeller.py         v2: evaluate it on the test sets (true grid: grid_true; a meter model's: grid_meter_<run>)
scripts/meter_ts_report.py       meter models per true time signature (compound against simple), from their meter_scores_<condition>.json -> outputs/meter_ts.md
scripts/rule_verdict.py          decides from the whole-piece benchmark which correction rules the demo keeps (publish_model.py --settings publishes it)
scripts/tune_beat_decode.py      tunes a labeller's beat decoding on validation windows (writes beat_decode.json)
scripts/audit_labels.py          how often a dataset's scores write a beat the performance contradicts (triplet / straight)
src/meter.py                     v2: the meter model (beat + note-encoder inputs, targets, alignment ground truth, augmentation, transformer, consistent Viterbi decoding, beat times refined from the notes)
src/preprocessing/gangqinpu.py   v2: Gangqinpu rows -> meter-model performances (transcribed notes, trusted bars' grids); its written scores -> score.py measures, labeller windows (aligned notes), references
src/pm2s_beats.py                PM2S's beat tracker (Liu et al. 2022, MIT, vendored): beats from the notes, an alternative to Beat This! for v2
scripts/build_meter_data.py      v2: whole performances with ground-truth grids: ASAP annotations (+ transcriptions, tracked beats), PERiScoPe score alignments, Gangqinpu (--gangqinpu)
scripts/fetch_gangqinpu.py       v2: download the Gangqinpu release's Parquet (gated: accept its licence on Hugging Face first)
scripts/compare_beats.py         PM2S against Beat This! on the whole-piece test inputs, scored against the ASAP beat annotations
scripts/fit_pm2s_noise.py        PM2S's beat-tracking errors fitted on Gangqinpu -> configs/beat_noise_pm2s.json (training a meter model for PM2S)
scripts/train_pm2s.py            PM2S's beat model retrained from scratch on our training splits only (pm2s_ho; PM2S_WEIGHTS / PM2S_TAG use it); --betas/--eps/--clip/--schedule cosine/--warmup: the stable settings
src/pkspell.py                   PKSpell (Foscarin et al., ISMIR 2021, MIT; vendored): key signature and every note's spelling from pitch classes and written lengths (respell a music21 score)
src/swing.py                     swung pairs written straight under a swing marking (the labelled notes, before rendering)
src/grid_sources.py              other sources of v2's grid: a perfect meter model where the ground truth reaches, the annotated beats, the seq2seq system's score aligned to the performance; the labeller's bar lines fed back to the decoder
src/dur_chooser.py               each written length chosen among the labeller's top 4 from the notes placed around it (a small MLP over candidate features)
src/synthetic.py                 v2: synthetic performances of written scores for the meter model (tempo, rubato, timing, articulation, velocity; exact grids)
scripts/fetch_pdmx.py            PDMX's public-domain MusicXML scores from Zenodo -> data/raw/pdmx/mxl (resumable; login node)
scripts/build_synthetic_meter.py v2: piano scores rendered (src/synthetic.py) -> data/processed/meter/{train,val}_synthetic.pkl + synthetic_report.json
scripts/postprocess_scores.py    PKSpell (_ps) and / or the engraving rules (_eg) on a system's scores as written already: a new system folder
scripts/train_dur_chooser.py     the duration chooser for a labeller: trained on the validation windows, measured on the test windows -> outputs/runs/<labeller>/dur_chooser.pt, dur_chooser.json
scripts/articulation_report.py   the articulation pilot: window duration accuracy, rare rhythms, MUSTER -> outputs/articulation
scripts/simplicity_report.py     simpler rhythms: rare rhythms against the reference scores, MUSTER, duration error -> outputs/simplicity
scripts/round14_report.py        the fourteenth round's report: pretrained meters and ensembles, more pretraining data, a pretrained labeller -> outputs/round14
scripts/round15_report.py        the fifteenth round's report: the candidate on PM2S's beats, its pretrained meters, seq2seq with PM2S, v2 on seq2seq's grid -> outputs/round15
scripts/fit_rhythm_prior.py      the rhythm prior of the beat decoding: beat families and their transitions from the training scores -> outputs/rhythm_prior
scripts/rhythm_report.py         the rhythm prior pilot's report -> outputs/rhythm
scripts/pretrain_labeller.py     masked-note pretraining of the labeller's encoder on unlabelled MIDI -> outputs/runs/nl_pt (train_labeller.py --init)
scripts/beat_errors.py           which beat-tracking errors cost v2 the most (missed, extra, off-beat, level) -> outputs/beat_errors
scripts/round13_report.py        the thirteenth round's report: the grid's worth, meter pretraining -> outputs/round13
scripts/fetch_aria_midi.py       Aria-MIDI (CC-BY-NC-SA): one subset's MIDI files streamed from Hugging Face -> data/raw/aria_midi
scripts/pretrain_meter.py        masked-beat pretraining of the meter model on unlabelled MIDI (PM2S beats) -> outputs/runs/meter_pt
scripts/round12_report.py        the twelfth round's report: the chooser, the new defaults, seq2seq with Gangqinpu -> outputs/round12
scripts/headroom.py              the ceiling of an idea before it is built: the labeller's top-k oracle (a duration / position chooser), the meter's best of alternative grids (local repair) -> outputs/headroom
scripts/pilot_report.py          the pilot's report: each idea at small scale with a go / no go -> outputs/pilot/report.md
scripts/make_ensemble.py         v2: a meter run that is several meter models (and / or views of the performance) averaged before the decoder (src/meter.py MeterEnsemble)
scripts/install_run.py           a run published to the model repo installed as a finished run under outputs/runs (a model trained on another account)
scripts/ensemble_report.py       the eleventh round's report: seeds and ensembles on the meter scores and whole pieces, paired against the release -> outputs/round11/report.md
scripts/pick_run.py              the best of several finished runs by their own validation score, linked under one name (chosen.json)
scripts/fetch_gangqinpu_audio.py Gangqinpu's recordings from the URLs the release lists (politely, resumable; for Beat This! on real audio)
scripts/build_gangqinpu_windows.py v2: Gangqinpu's written scores as labeller / seq2seq windows -> data/processed/{train,val,test}_gangqinpu (+ report.json)
scripts/gangqinpu_inputs.py      whole-piece inputs + references from Gangqinpu's test split (aligned notes, Transkun on the recording, Beat This!'s beats) -> outputs/system_eval_gangqinpu
scripts/track_meter_data.py      Beat This! on Gangqinpu's recordings, PM2S on the notes: real beats stored for training (--tracked) and testing
scripts/compare_render.py        Beat This! on MAESTRO recordings vs on renders of the same performances (does a SoundFont stand in?)
scripts/fetch_beat_this_data.py  Beat This!'s published training data (spectrograms, annotations) without ASAP
scripts/export_beat_this.py      the v6 data in Beat This!'s format: recordings and renders, classical / modern balanced, folds by piece, .meter targets
scripts/train_beat_this.py       Beat This! from scratch or fine-tuned (--init, --fold, --multitask); --assemble: a model set
scripts/track_eval_beats.py      the evaluation's recordings tracked by a model set (the full model; a fine-tuned test piece refused)
scripts/fetch_pianocore_audio.py ATEPP / GiantMIDI-Piano recordings from YouTube (their metadata's links)
scripts/retranscribe_pianocore.py those recordings re-transcribed with Transkun, put on the original transcription's clock (score map kept)
scripts/train_meter.py           v2: train the meter model (ASAP + real + PERiScoPe, per-source validation)
scripts/eval_meter.py            v2: tune its decoder on validation, score its grids (clean / real / periscope), save them for the labeller; --oracle: the best grid the tracked beats allow
pace/train.sbatch                PACE GPU job: train + evaluate
pace/reevaluate.sh               evaluate finished runs: what is missing, one job per run or per test set
pace/beats.sh                    the beat batch (ground-truth beats, Beat This!, 3 beat runs)
pace/tsearch.sh                  the time-signature batch (search modes on the best models, 3 runs)
pace/bd_setup.sh                 Beyer & Dai's environment, code, forks and checkpoint (once)
pace/system_eval.sh              system-level comparison: ours vs Beyer & Dai on whole pieces
pace/labeller.sh                 v2 Phase 1: labels for every split, then two note labellers (true grid)
pace/train_labeller.sbatch       one note labeller: train + evaluate (resumes from last.pt)
pace/meter.sh                    v2 Phases 2 + 3: the meter model, then the labellers on its grids (second round)
pace/v2.sh                       v2 third round, two waves: meter models, oracle, grid-noise labellers, every labeller on every grid, whole-piece comparison
pace/v2_jobs.sh                  the work of pace/v2.sh's jobs (several models per GPU job)
pace/v2_round4.sh                v2 fourth round: tempo prior in the meter decoder, labellers kept on onset F1, length tidying, deletion settings, beat ablation
pace/rebuild.sh                  data/processed rebuilt with the 2026-11-22 data fixes (old data kept, same vocabulary)
pace/v2_release.sh               the release: its configuration scored on whole pieces, models/ built, paired comparisons
pace/v2_level.sh                 v2 fifth round: the written-tempo head for the note-value level, trained, tuned, scored
pace/v2_gangqinpu.sh             v2 sixth round: meter models trained with Gangqinpu; the grid's beat times taken from the notes
pace/v2_pm2s.sh                  v2 seventh round: PM2S retrained without our test pieces, its beats on whole pieces, a meter model for it
pace/v2_compound.sh              v2 eleventh round: the tracker's level per stretch fitted and replayed, compound meters weighted; meter_v5_lv / _cw / _lvcw trained, evaluated, on whole pieces (6 jobs)
pace/v2_tempo.sh                 v2 tenth round, second follow-up: the meter decoder's piece-tempo prior tuned (meter_v4_gq_pt) and measured, the two-voice writer (_tv) (5 jobs)
pace/v2_pilot.sh                 v2 pilot: ensembles of trained models, synthetic data (12k steps), stable PM2S (16k steps), d80, per-piece choice: go / no go (8 jobs)
pace/v2_articulation.sh          articulation pilot: nl_gq's recipe 20k steps without / with the articulation augmentation (5 jobs)
pace/v2_simplicity.sh            simpler rhythms: the complexity penalty, plain lengths, the jump fix, on whole pieces (4 jobs)
pace/v2_round14.sh               fourteenth round: pretrained meters (full, ensembled), more pretraining data, beat errors, a pretrained labeller (19 jobs)
pace/v2_round15.sh               fifteenth round: the release candidate on PM2S's beats, its meter pretrained, seq2seq with PM2S, v2 on seq2seq's grid (12 jobs)
pace/v2_round15b.sh              round 15, part b: the team's Hugging Face release and the candidate with beat decoding on our test pieces (5 jobs)
pace/v2_rhythm.sh                the rhythm prior pilot: fit, tune with and without, whole pieces (6 jobs)
pace/v2_round13.sh               thirteenth round: the grid's worth (_og, _ogt, _s2g, _rf) and meter pretraining on Aria-MIDI
pace/v2_round12.sh               twelfth round: round 11, the duration chooser and new defaults, seq2seq with Gangqinpu, round 9, one stage after another
pace/v2_headroom.sh              headroom tests: the labeller's top-k oracle and the meter's alternatives oracle (4 jobs)
pace/v2_pilot3.sh                v2 pilot part 3: PKSpell, engraving (clefs, stems), swing on the whole-piece benchmark (4 jobs)
pace/v2_pilot2.sh                v2 pilot part 2: 2/4 against 4/4: one meter per piece (no training), repetition features, tolerant training (12k steps) (6 jobs)
pace/v2_ensemble.sh              v2 eleventh round: two more meter_v4_gq seeds, meter ensembles (seeds, test-time views), whole pieces against the release (7 jobs)
pace/v2_decode2.sh               v2 tenth round follow-up: each correction rule added to the models alone (nl_gq, nl_gq_mc), the rule verdict published (4 jobs)
pace/v2_decode.sh                v2 tenth round: beat decoding tuned, the label audit, nl_gq_mc (contradicted labels masked), meter_v4_gq_lt (local tempo), every rule on whole pieces (8 jobs)
pace/v2_timing.sh                the timing check on whole pieces, ASAP and Gangqinpu (3 jobs; pace/v2_pm2s2.sh measures it too)
pace/v2_pm2s2.sh                 v2 ninth round: PM2S retrained with stable optimisation (two learning rates, the better picked), its meter model, MIDI input on ASAP and Gangqinpu
pace/v2_gqlabel.sh               v2 eighth round: the labeller trained with Gangqinpu's scores, whole pieces on Gangqinpu's test split, meter_v4_gq longer, the meter model's second seed
pace/v2_render.sh                Beat This! (released) on renders of every training performance; meter models on those beats (4ak)
pace/v2_data.sh                  the v6 data (more PERiScoPe, ATEPP / GiantMIDI-Piano re-transcribed, Aria-MIDI's new works, all Gangqinpu recordings) and the v6 models (4al)
pace/V6_RUNBOOK.md               exactly what to run on PACE for 4al-4am, in order, with a check after each step
pace/v2_btft.sh                  our Beat This!: from scratch without ASAP, fine-tuned plain and multi-task, cross-fitted; meter_v6_ft / _ftm (4am)
tests/test_scoreformer.py        model checks + chained prompts == training prompts
tests/test_decoding.py           chained / guarded / meter / time-signature search with a stand-in model
tests/test_pipeline.py           demo pipeline end to end: windowing, every mode, output budget, banned tokens
tests/test_context_notes.py      context notes: exact neighbours, unchanged window notes, both models
tests/test_metrical.py           metrical labels: synthetic precision / recall, coverage, the aux head
tests/test_training_stop.py      LR schedule, early stopping, cooldown, resume, status.json, atomic saves
tests/test_eval_plan.py          src/eval/plan.py rules + evaluate_pieces.py --only-missing end to end
tests/test_reevaluate.py         pace/reevaluate.sh (per run / per test set), pace/beats.sh, pace/tsearch.sh: what they submit
tests/test_system_eval.py        system-level comparison: inputs, our pipeline on them, aggregation, job graph
tests/test_notelabels.py         v2: labels, ties, rendering, grid features, GridNoise, dataset, labeller training / evaluation
tests/test_meter.py              v2: meter targets, decoding (vs a plain Viterbi), oracle, note encoder, alignment ground truth, augmentation, time limit + resume, --extend, refined beat times, end to end, job graph
tests/test_gangqinpu.py          v2: Gangqinpu notes, beat filters, grids, release reading, build / train / evaluate, batch shares, pace/v2_gangqinpu.sh
tests/test_gangqinpu_scores.py   v2: Gangqinpu's written scores (ties, graces, pickups, parts), windows and labels, extra-notes-only noise, build + train + evaluate, whole-piece inputs, pace/v2_gqlabel.sh
tests/test_pm2s.py               PM2S: post-processing, the tracker on random weights, the weights' hash, beat_source, system names
tests/test_publish.py            publishing: archive, the gate, --force, refusals, the demo's update + swap, the batch jobs' hook
tests/test_readable.py           the readability rules: jumps (and what is no jump), lengths (and what is left), stems and hidden rests, the switches
tests/test_check_env.py          scripts/check_env.py: blocked / missing / failed, the Code Integrity log's paths
tests/test_beat_levels.py        the tracker's levels: found, fitted, replayed by meter kind, old configs unchanged, compound weighting, the report, pace/v2_compound.sh
tests/test_piece_tempo.py        the piece-tempo prior: its reference and term, a stretch at double speed fixed, its tuning, the jobs' task, pace/v2_tempo.sh
tests/test_chain.py              the v6 stages queued behind each other (AFTER), pace/v2_data.sh's PM2S arm (STAGE=pm2s too), its whole pieces two systems a job (STAGE=evals; pace/v2_jobs.sh beatdecode) and STAGE=extend (pace/v2_jobs.sh extend), pace/v2_btft.sh STAGE=resume, the v6 meter recipes
tests/test_synthetic.py          synthetic performances: rendering a written score, the build script, the PDMX unpacking, pace/v2_pilot.sh
tests/test_articulation.py       the articulation augmentation, its flag and recipes, pace/v2_articulation.sh
tests/test_simplicity.py         rhythm complexity, the penalty, plain lengths, the report's counts, pace/v2_simplicity.sh
tests/test_round14.py            the labeller's pretraining and --init, joined meter stores, beat errors, the recipes, the report, pace/v2_round14.sh
tests/test_round15.py            the PM2S meters' recipes, the systems' names (_spm, _s2g_<run>), the report, pace/v2_round15.sh
tests/test_rhythm_prior.py       the sequential beat decoding, the prior's counts, the tuner's settings, the report, pace/v2_rhythm.sh
tests/test_grid_sources.py       grid sources, the refinement loop, their systems, meter pretraining, pace/v2_round13.sh
tests/test_dur_chooser.py        the duration chooser's features, training, use in placed_notes and V2Pipeline, the _dc system, the new defaults, pace/v2_round12.sh
tests/test_headroom.py           headroom tests: the top-k oracle, the alternative grids and their per-stretch scores, pace/v2_headroom.sh
tests/test_score_rules.py        PKSpell (exact 1-D k-means, respelling), engraving, swing, their system options, postprocess_scores.py, pace/v2_pilot3.sh
tests/test_bar_length.py         2/4 against 4/4: consistent_meter, rep_features, tolerant targets / loss, the new grid scores, pace/v2_pilot2.sh
tests/test_ensemble.py           meter ensembles: views, the probability mixture, ensemble runs loading like trained ones, make_ensemble.py, pace/v2_ensemble.sh
tests/test_rule_verdict.py       the rule verdict: its decisions, publishing it, the demo following it, pace/v2_decode2.sh
tests/test_beat_decode.py        the beat decoding, its tuner, the contradicted-label audit and mask, the local tempo term, the switches, pace/v2_decode.sh
tests/test_timing.py             the timing check: moved / kept notes, meters, lengths, whole beats (and what stays), the pipeline's switches, pace/v2_timing.sh
tests/test_playback.py           grace notes and rolled chords in the score MIDI: timing, rolls across staves, tied chords, nothing held on
tests/test_glissando.py          glissandos: the detector (and what it must not take), the ends, the line and the MIDI, V2Pipeline on / off, the switches
tests/test_pm2s_train.py         PM2S retrained: targets, augmentation, training and resuming, the stable settings, the weights' tag, pick_run.py, pace/v2_pm2s.sh and v2_pm2s2.sh, --real-beats synth
tests/test_tracked.py            real tracker output: the recordings' download, tracking the data, the real / simulated mix, real beats at test
tests/test_tempo.py              the grid's tempo: per-bar and printed marks, rit. / a tempo, the score MIDI played at them, a pickup
tests/test_render.py             FluidSynth renders, the rendered tracker in the meter data (shards, resume, merge), trackers in order of preference
tests/test_bt.py                 our Beat This!: folds, model sets, the export and its mix, the download, tracking by one or two sets, training / assembling, a run past the recipe's epochs finished, a resume from a checkpoint holding numpy scalars
tests/test_bt_multitask.py       the multi-task Beat This!: frame targets, the head, its loss, stripping it, the .meter files, its dataset
tests/test_data_v6.py            the v6 data: capped performer-diverse selection, links, the two-step re-transcription alignment, extra folders, sources, leaving Aria out
tests/test_v2_system.py          v2 system: onset-scale F1, rescoring, the export (per-bar fallbacks, overflow, spelling, playback tempo, grace notes, rests), the synthesizer, V2Pipeline (staves, grace notes, deletion threshold, length tidying), the demo, pace/v2.sh, v2_round4.sh and v2_jobs.sh
tests/test_preprocessing.py      scores -> training data: chord ties, pickups, composition ids, time maps; plan.py leaves v2 runs alone
tests/test_compare_runs.py       the comparison tables: bold best, dashes, alignment, margin order, CSV; the paired system comparison
tests/test_release.py            the release: export (no optimizer, vocabulary, decoder, refusals), download + verify, pace/v2_release.sh
tests/test_beats.py              beats vs ASAP annotations, features, tracker errors (bar classes, octave stretches, profiles, fit, vs Beat This!), tracker folds, train / eval / demo
tests/test_context_noise.py      context corruption: off = unchanged, on = only the context changes
scripts/analyze_chained.py       why chained decoding loses notes (from saved predictions)
scripts/simulate_guard.py        guarded decoding estimated offline, per guard margin
scripts/export_musicxml.py       MusicXML from saved predictions (no GPU)
scripts/           build_dataset, make_bd_split, fetch_maestro_audio, transcribe, fit_noise,
                   build_transcribed, train_xgb_detector, audit_data
tests/test_integrity.py   leakage, pairing, array and loader checks
tests/test_roundtrip.py   tokens -> MusicXML -> tokens
docs/handoff.md           where things stand, open problems, options for next steps
docs/experiments.md       every round of experiments and its results
docs/data.md, demo.md, baselines.md, model_card.md, repo_layout.md   the rest of the documentation
```
