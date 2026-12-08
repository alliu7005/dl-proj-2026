# Already tried: read this before running anything

One line per idea: what it was, what it did on whole pieces, and whether it stayed. The numbers and
the reasoning are in [experiments.md](experiments.md) (by round) and the `outputs/*/report.md` files
on PACE. Updated 2026-12-08.

**How to read it.** MUSTER mean error, %, lower is better. Four test conditions:
- ASAP recordings: 24 performances, 11 pieces.
- ASAP clean MIDI: 59 performances, 14 pieces.
- Gangqinpu recordings: 58 pieces.
- Gangqinpu aligned notes: 58 pieces.

A difference is "paired": A minus B per performance, with a 95% bootstrap interval over pieces.
"Beyond chance" means the interval excludes 0. A training seed alone moves results by about 0.2
(labeller) to 1.5 (meter model), so a single run's gain below that is not a result.

## The best system now

`nl_gq_tpgs` + `meter_v4_gq_pmhs` on our retrained PM2S's beats (`pm2s_hos`), tidied, notes deleted
only above p 0.95. Picked on validation (`outputs/final_labeller/val.md`), so its test numbers are honest:

| system | ASAP rec. | ASAP MIDI | Gangqinpu rec. | Gangqinpu MIDI |
|---|---|---|---|---|
| **`nl_gq_tpgs` + `meter_v4_gq_pmhs`** (`_d95_tidy_pm_rpm_hos`) | **10.00** | **10.30** | 3.74 | 3.64 |
| the same labeller recipe, seed 1 | 10.01 | 10.28 | 3.77 | 3.60 |
| `nl_gq` + `meter_v4_gq_pmhs` (before the successor labeller) | 10.46 | 10.72 | 3.80 | 3.71 |
| + short-bar fix and beat decoding (`_d95_tidy_jf_bd_pm_rpm_hos`) | 9.78 | 10.11 | 3.66 | 3.56 |
| the same on NoteBeats' beats (`..._rpm_nbbase`; see below) | 9.85 | 9.98 | 3.49 | 3.41 |
| seq2seq `sf_c128_gq30`, PM2S's beats (`_spm_hos`) | 9.99 | 10.68 | 4.02 | 4.04 |
| seq2seq `sf_c128_gq30` (`_sb`) | 10.18 | 11.45 | 3.87 | 3.98 |
| Beyer & Dai | 11.11 | 11.08 | 8.07 | 7.65 |
| true beats + perfect meter model (`_ogt`, a ceiling) | 8.98 | 8.97 | 3.76 | 3.29 |

## Open: not yet measured on the best system

These are the only leads with evidence behind them. Check here before starting anything else.

- **NoteBeats' beats for the best meter model (`_rpm_nbbase`).** Against PM2S's (`_hos`), both with `_jf_bd`:
  validation -0.63 / -0.58 recordings, -0.34 / -0.41 MIDI (two labeller seeds, three of four beyond chance);
  Gangqinpu -0.17 / -0.15 recordings, -0.14 / -0.12 MIDI; ASAP test level (+0.08, -0.13). Picked on
  validation it is the next default; not yet combined with d80.
- **A grid selector.** The best of 7 grids per performance, chosen with the truth (`scripts/grid_oracle.py`):
  -0.92 / -0.71 validation, -0.64 / -0.84 ASAP test, -0.31 / -0.30 Gangqinpu. The ceiling for picking
  a meter model or beat tracker per piece; no selector built.
- **Pending on PACE (2026-12-08):** roadmap2 (`_jd` joint decoding, same-onset attention `_rel`, chord-tone
  completion `_cp`, predicted grids in training `_oof`) -> `outputs/roadmap2/*.md`; roadmap3 (audio fusion,
  `nl_gq_tpgs_au`) -> `outputs/roadmap3/*.md`; OMR-NED of all 24 recordings -> `outputs/system_eval/omr_ned/`.
- **The Scoreformer attention arms** (a0-a6, `outputs/attention/report.md`): one seed each, validation
  only, all within chance of a0. a5 (beat rotation, holes filled) was best (-0.35, [-0.79, +0.07]).
  `bash pace/attention.sh seeds` gives a0, a5, a6 seeds 1 and 2 before any decision.

## Roadmap round (2026-12-08): on `nl_gq_tpgs` + `meter_v4_gq_pmhs`

Validation decides; test in brackets. `outputs/attention2/`, `outputs/roadmap1/`, `outputs/roadmap2/grid_oracle_*.md`.

| tried | result | kept |
|---|---|---|
| Short-bar fix (`_jf`) | -0.01 to -0.04 (beyond chance on MIDI) | yes |
| **Short-bar fix + beat decoding (`_jf_bd`)** | **-0.04 / -0.12 val, -0.22 / -0.19 test**; seed 1 the same | **yes** |
| d80 instead of d95, with `_jf_bd` | -0.11 MIDI (val and test, beyond chance); -0.01 to -0.03 recordings | yes |
| Meter `meter_pmhs` seeds 1-3 (no Gangqinpu) | +0.2 to +1.1 worse than `meter_v4_gq_pmhs` | no |
| Meter attention: interleaved (`_it`), next-beat (`_nx`) | +0.23 to +0.31 / level | no |
| Labeller block attention (`nl_gq_tpgs_bl`) | +0.04 to +0.12, seed 1 level | no |
| Meter trained for NoteBeats' beats (`meter_nbhs`, `_s1`) | val recordings -0.53 / -0.70, but test +0.74 / +0.04, MIDI mixed | no; the beats alone do as well (above) |
| Oracle study, window metrics (`outputs/oracle_study/report.md`) | on the system's grid onset F1 is 0.26-0.32 against 0.80-0.82 on the true grid: the grid is the bottleneck. On the true grid perfect onsets give +0.06-0.09, perfect lengths duration acc. +0.11, missing chord tones note F1 +0.016 | guides the work |

## Beats

| tried | result | kept |
|---|---|---|
| Beat This! on the recording | 6 of 24 ASAP recordings at double tempo, 4.1 points each | no (PM2S) |
| Beat This! on MIDI rendered to audio | -2.81 when the recording's beats replace it: a large loss | no |
| Beat This! downbeats regularised by an HMM | downbeat F never better (0.54-0.64 vs 0.646) | no |
| PM2S, released weights | trained on our ASAP test pieces: a leak (+1.40 when retrained without it) | no |
| PM2S retrained with its own optimiser (`pm2s_ho`) | unstable: training loss rose | no |
| **PM2S retrained stably (`pm2s_hos`)** + its meter | **-2.33** ASAP rec., **-4.29** MIDI, **-0.33 / -0.81** Gangqinpu | **yes** |
| Beat times from the notes (`_rf` snap + fill) | -0.26 clean MIDI only, 0 on recordings | option |
| NoteBeats (`nb_base`) with `meter_v4_gq_pmhs` | beat F better; whole pieces level | open (above) |
| Beat This! fine-tuned on classical + pop piano | no gain | no |
| v6: our own Beat This! fine-tunes on the v6 data | never built (a week, ~200 GB of downloads, a 300 GB quota) | not run |

## Meter model

| tried | result | kept |
|---|---|---|
| Note encoder over each beat's notes | overfit (peaked at 4k steps); without it, better everywhere | no |
| PERiScoPe's works as meter data | +0.05 downbeat F, +0.12 time signature (PERiScoPe test) | yes |
| Longer training (60k) | same as 30k on average; seeds differ by 0.07 time sig. | - |
| Larger model (14.2M) | overfit, worse on every test set | no |
| Tempo prior in the decoder (`_tp`) | -0.47 clean MIDI (beyond chance) | yes |
| Note-value level: tempo / density priors, labeller confidence, tempo head (`meter_v3_th`, `_ft`) | none beat the decoder's own choice | no |
| Gangqinpu as half the meter data (`meter_v4_gq`) | Gangqinpu time sig. 0.54 -> 0.79; classical level | yes |
| Meter ensembles on Beat This!'s beats (`ens3t`) | -0.90 ASAP rec. | superseded by PM2S |
| Meter ensembles on PM2S's beats (`pmhs_ens4`) | +0.24 / +0.35: worse | no |
| Pretraining on Aria-MIDI (`_ptr`), its ensemble | +0.49 / +0.52, ensemble +0.29 / +0.38: worse | no |
| Time-signature prior (`_tsp`) | +0.38 / +0.49: worse | no |
| Compound meters weighted up / tracker level errors replayed (`meter_v5_*`) | none better; `lvcw` +1.02 clean | no |
| Local tempo term (`meter_v4_gq_lt`) | -0.02 | no |
| Piece-tempo prior (`meter_v4_gq_pt`) | tuning chose weight 0 (validation has no tempo switches) | no |
| Repetition features; bar-length-tolerant training; synthetic PDMX performances; test-time augmentation | pilot no-go | no |
| One meter per piece (2/4 vs 4/4 merged) | level | demo default |
| The seq2seq model's grid for v2 (`_s2g`) | +8.3 / +6.2: far worse | no |
| Refinement loop (labeller votes for bar lines, `_rf`) | -0.07 clean only | no |

## Note labeller

| tried | result | kept |
|---|---|---|
| Trained only on true grids (`nl_base`) | deletes real notes on tracked grids (MUSTER missing 34%) | no |
| **Tracker timing errors on the training grid (`--grid-noise 0.8`)** | missing 34% -> 12-15%; MUSTER 21.1 -> 15.1 clean | **yes** |
| Checkpoint picked on onset F1 (`_f1`) | +0.45 / +0.94: deletes more | no |
| Larger labeller (`nl_large`, 85.6M) | no better | no |
| **Gangqinpu scores as half the windows (`nl_gq`)** | Gangqinpu onset F1 0.882 -> 0.921; the pop gain | **yes** |
| Contradicted labels masked (`nl_gq_mc`) | -0.01 / -0.04: level (pop labels were not the cause) | no |
| Masked-note pretraining on Aria-MIDI (`nl_gq_ptl`) | +0.13 Gangqinpu: worse | no |
| Articulation augmentation (`nl_gq_art`) | no go | no |
| Time-pitch attention, DuET's (`nl_gq_tp`) | level; worse on Gangqinpu seed 0 | no |
| Grid-aware attention (`nl_gq_tpg`) | level | no |
| **Successor attention (`nl_gq_s`), full length** | **-0.40 ASAP rec., -0.36 MIDI** (both seeds beyond chance); Gangqinpu -0.05 / -0.10 | **yes** |
| Successor + grid-aware (`nl_gq_tpgs`), full length | same as successor alone (-0.06, chance) | yes, picked on validation; either is fine |
| Learned duration chooser over the top 4 lengths | no gain | no |

## Decoding and score rules

| tried | result | kept |
|---|---|---|
| Delete only above p 0.95 (`_d95`) / 0.8 (`_d80`) / keep all | -0.2 on recordings, within 0.02 of each other | d95 (recordings), d80 (MIDI) |
| Length tidying (`tidy`) | -0.06 / -0.09 | yes |
| Beat decoding of the labeller (`_bd`) | -0.18 / -0.20 on the PM2S path | yes; not yet on `nl_gq_tpgs` |
| Short-bar fix (`_jf`) | -0.03 to -0.13 everywhere | yes; not yet on `nl_gq_tpgs` |
| Timing check (`_tc`), whole-beat check (`_tb`) | +0.45, +0.28: worse | no |
| Simpler rhythms (`_sp10`, `_sp20`, `_sl`), rhythm prior | +0.3 to +1.2: worse | off |
| Two voices to a staff (`_tv`) | -0.09 / -0.24 | yes |
| PKSpell spelling (`_ps`) | spelling better; MUSTER +0.01 | option |
| Engraving stems (`_eg`), swing (`_sw`) | level | readability only |

## Seq2seq (Scoreformer)

| tried | result | kept |
|---|---|---|
| Score2Seq 10M -> Scoreformer 45M, unregularised | overfit (best at epoch 3 of 20) | no |
| Dropout 0.2, weight decay 0.1, lr 2e-4, early stopping | val loss 0.275 -> 0.241 | yes |
| Context notes + metrical head, together | onset F1 nearly doubled (0.177 -> 0.323) | yes |
| Beats as input (`--beats`) | onset F1 +0.03 to +0.05 | yes |
| 128 / 64 context notes (`c128`) | better | yes |
| Gangqinpu as 30% of windows (`sf_c128_gq30`) | -3.8 / -3.7 on Gangqinpu | yes |
| PM2S's beats instead of Beat This! (`_spm_hos`) | -0.18 rec., -0.76 MIDI; +0.15 Gangqinpu rec. | for classical |
| Clean-only training (`sf_clean`) | worst everywhere | no |
| H1: synthetic Transkun noise | -0.010 note F1: worse | no |
| H2: corrupted prompts (context noise) | seeds disagree: inconclusive | no |
| H3: real transcriptions (PERiScoPe) | +0.049 note F1, both seeds | yes |
| Guarded decoding (margin 0) and meter consistency | better than chained on every model | yes |
| `piece` mode; time-signature search (`tsearch*`) | no better than meter mode | no |
| Hiding decoder history in training (`hist50`, `metr50`) | worse than hiding nothing | no |
| Choosing seq2seq or v2 per piece | ceiling 0.06-0.43; no selector built | no |
