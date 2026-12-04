---
tags:
- music
- piano
- music-transcription
- sheet-music
- musicxml
- symbolic-music
library_name: pytorch
pipeline_tag: other
---

# Piano score models (dl-proj-2026)

These models turn a piano performance into a written score. The performance comes as MIDI, for
example Transkun V2's transcription of a recording; the score comes out as MusicXML. They run with
the project's code. The repo has a web demo (`demo/app.py`) and a command-line tool
(`scripts/audio_to_score.py`).

```bash
git clone <the project's repo> && cd dl-proj-2026
conda env create -f environment.yml && conda activate dl-proj
python scripts/download_models.py                  # dat-dev/scoreformer -> models/, checked against manifest.json
python demo/app.py                                 # http://127.0.0.1:7860: a recording in, a score out
                                                   # (it pulls a newer default by itself: at start, then hourly)
python scripts/audio_to_score.py recording.wav --v2
```

## The models

| folder | what | parameters | trained run |
|---|---|---|---|
| `v2_labeller/` | **v2 note labeller.** A transformer encoder over a window of performed notes, with per-note heads: keep or delete, bar correction, position in the bar, written length, staff, grace / arpeggio / ornament flags. `beat_decode.json`: its tuned beat-by-beat decoding. | 25.6M | `nl_v6` (since 2026-12-03): the v6 data, a larger and rebalanced classical half (PERiScoPe up to 30 performances per work, ATEPP, GiantMIDI-Piano, Aria-MIDI) beside Gangqinpu's scores; until then `nl_gq_mc` |
| `v2_meter/` | **v2 meter model.** A transformer over the piece's tracked beats predicting bar starts, beat lengths and time signatures. A Viterbi search then decodes one consistent grid for the whole piece. `decode.json` holds its tuned decoder, including a prior on the written tempo; `config.json` says which tracker's beats it was trained for (the demo gives it those). | 4.8M | `meter_v4_gq_pmhs` (since 2026-12-03): trained for the beats of our PM2S (`pm2s/`), with Gangqinpu's pop, folk and jazz performances as half of every batch; until then `meter_v4_gq`, for Beat This!'s |
| `pm2s/` | **PM2S's beat tracker** (Liu et al., ISMIR 2022: beats and downbeats from the notes themselves, no audio), retrained by us without any of our test pieces (its released weights trained on all of ASAP), with stable optimisation. The beats `v2_meter` reads. | 27.5M | `pm2s_hos` (since 2026-12-03) |
| `beat_this_ft/` | **Our fine-tuned Beat This!** (Foscarin et al., ISMIR 2024), retrained without ASAP and fine-tuned on piano recordings and renders, classical and pop. Present only when the default `v2_meter` was trained on its beats. | - | none yet (`bt_ft_full` / `bt_ftm_full` when one is published) |
| `seq2seq/` | **The seq2seq score model (Scoreformer).** An encoder-decoder that writes score tokens window by window, with beats as an input. | 44.9M | `sf_c128_gq30`: 30% of its training windows from Gangqinpu (until 2026-12-01: `sf_base_reg_cab_c128`, classical only) |

- **The folders change as training goes on.** `manifest.json` says which run each folder holds
  (`models.<folder>.source_run`, its test scores, and `history`). A newly trained run replaces
  one when it scores at least as well on the test sets both were scored on
  (`scripts/publish_model.py`). Every published run stays under `runs/<run>/`, and every new
  default is tagged `<date>-<folder>-<run>`.
- **v2** = Transkun V2 (a recording's notes) -> PM2S (`pm2s/`, the beats of those notes, or of a
  MIDI file's) -> `v2_meter` (the grid of the whole piece) -> `v2_labeller` (every note placed in
  it). A meter model for Beat This!'s beats gets Beat This!'s instead: the code reads which from its
  `config.json`. It runs with: notes left out only when the labeller's p(delete) > 0.95, written
  lengths tidied, the labeller's beat decoding (`manifest.json` `settings`).
- **A meter model and its tracker go together:** a meter model for PM2S's beats is made the default
  only with the PM2S weights it was trained on in `pm2s/`, and one for our fine-tuned Beat This!'s
  only with that model in `beat_this_ft/` (`scripts/publish_model.py`).
- **The demo's extra system** `v2_btft` (`src/release.py EXTRA_SYSTEMS`) uses two archived runs, not
  the default: `runs/meter_v6_ftm/` (a meter model for our fine-tuned Beat This!'s beats) and
  `runs/bt_ftm_full/` (that tracker). `scripts/download_models.py` fetches these two with the default
  models, and no other part of the archive. They are worse than the default on the benchmark and are
  there to compare by ear.
- **Each folder has the model's vocabulary** (`vocab.json`), the one it was trained with. A
  vocabulary from another data build gives other token ids, and the code refuses it.
- **`manifest.json`** lists every file with its sha256.
- **The checkpoints** hold the weights and the model config only (no optimizer state).

## Training data

- **ASAP**, from Beyer & Dai's corrected fork: performances aligned to their scores, with beat
  annotations. The clean MIDI gets synthetic transcription noise fitted on Transkun V2's real
  errors.
- **Real Transkun V2 transcriptions** of the ASAP performances whose audio Transkun never trained
  on (MAESTRO's test and validation audio).
- **PianoCoRe's PERiScoPe subset**: Transkun V2 transcriptions aligned note by note to scores.
- **Gangqinpu** (Wayne42/gangqinpu, CC BY-NC-SA 4.0; all three models): web piano recordings of
  pop, folk, jazz and classical arrangements, Transkun V2 transcriptions aligned to their scores.
  Its training split only; its test split holds every score close to one of our test pieces.
- **Test split:** Beyer & Dai's, 14 pieces / 59 performances. 24 of the performances have a real
  recording.

## Evaluation

Whole pieces, scored with Beyer & Dai's metrics (MUSTER and score similarity). Error rates in %,
lower is better. MUSTER mean on real audio (24 performances, transcribed by Transkun) / clean MIDI
(59):

| system | MUSTER mean real / clean |
|---|---|
| Beyer & Dai (ISMIR 2024, their checkpoint) | 11.14 / 11.05 |
| **v2 (`nl_v6` + `meter_v4_gq_pmhs` on `pm2s_hos`'s beats: this release, since 2026-12-03)** | **10.12** / **10.39** |
| seq2seq (`seq2seq/` = `sf_c128_gq30`, meter decoding) | 10.18 / 11.45 |
| seq2seq before it (`sf_base_reg_cab_c128`, classical only) | 10.65 / 11.74 |
| v2 before (`nl_gq_mc` + `meter_v4_gq` on Beat This!'s beats, beat decoding) | 12.47 / 14.65 |
| v2 with the classical-only meter model (`meter_v3`, release v2-round4) | 12.31 / 14.53 |

- **Why v2 moved to PM2S's beats (2026-12-03):** with the same models in every other way, PM2S's
  beats of the notes cut v2's error by 2.1 (real) and 4.1 (clean) MUSTER points on ASAP and by 0.7
  on Gangqinpu's aligned notes (all beyond chance; level on Gangqinpu's recordings: -0.17, within).
  Beat This! tracks recordings, not notes, and on MIDI it has only a rendering to track. The v6
  labeller `nl_v6` on those beats is better again on ASAP real (-0.27, beyond chance) and worse on
  nothing. The new release against the one before (`nl_gq_mc` + `meter_v4_gq` on Beat This!'s
  beats): 10.12 / 10.39 against 12.47 / 14.65 on ASAP real / clean, 3.76 / 3.62 against 3.93 / 4.41
  on Gangqinpu's recordings / aligned notes. The larger v6 labeller (`nl_v6_large`, 85.6M) and the
  v6 meter models were no better on these beats (`runs/` keeps them). These whole-piece results
  also chose the release, so they are not an unbiased estimate of it.
- **Outside classical piano** (58 Gangqinpu test pieces, mostly pop, transcribed from their
  recordings; MUSTER mean): seq2seq (`sf_c128_gq30`) 3.87, v2 (`nl_gq` + `meter_v4_gq`) 4.00,
  Beyer & Dai 8.07; the classical-only models: v2 6.18, seq2seq 7.69. On ASAP, v2 with these models:
  12.71 / 14.86.
- **Why the seq2seq model changed:** trained with Gangqinpu, its error is lower than the one before on
  all four conditions (ASAP real / clean, Gangqinpu real / aligned notes: 10.18 / 11.45 / 3.87 / 3.98
  against 10.65 / 11.74 / 7.69 / 7.64), and lower than v2's (`nl_gq` + `meter_v4_gq`, 12.79 / 15.01 /
  4.13 / 4.52) on the same four: beyond chance on ASAP real and clean and on Gangqinpu's aligned notes,
  within chance on Gangqinpu's recordings (paired over pieces, 95% bootstrap).
- **Why the default meter model is the Gangqinpu one:** people bring songs, not only classical
  pieces. On Gangqinpu's real recordings, `meter_v4_gq` gets the time signature right 0.79 of the
  time against 0.54 for `meter_v3`, and the note-value level 0.75 against 0.65. On the classical
  meter scores the two are equal. On whole classical pieces it is a little worse: +0.39 on real
  recordings (within chance), +0.65 on clean MIDI (outside chance). `meter_v3` stays available as
  release tag `v2-round4`.

- **Comparing the two systems on real audio** (v2 with `meter_v3`):
  - v2 is better on pitch (2.26 vs 3.06), extra notes (11.80 vs 13.48) and spelling (6.58 vs
    10.92).
  - The seq2seq model is better on onsets (9.90 vs 13.82), offsets and missing notes.
- **Outside classical piano:** on an anime piano arrangement in 4/4 throughout, seq2seq switched
  time signature 6 times and wrote 37 extra bars, while v2 kept 4/4. One piece, judged by ear.
- **Window level (PERiScoPe), v2:** onset F1 0.488. With the true metrical grid it would be
  0.857, so most of v2's error is the meter model's grid.
- The project's `docs/experiments.md` has every round.

## Limitations

- **Note values at the wrong metrical level.** The meter model often writes a whole piece at half
  or double values: 3/8 for 3/4, 2/4 for 2/2. It gets the level right for 64% of test
  performances, and time signature accuracy per bar is 0.44 on real recordings and 0.64 on
  PERiScoPe. Choosing the level afterwards did not help (round 5).
- **The beats come from the transcription.** PM2S reads the transcribed notes, so a transcription
  error is a beat-tracking input error too; on Gangqinpu's recordings PM2S's beats help little
  (-0.17 to -0.22 MUSTER against Beat This!'s with the same models, within chance). (Before 2026-12-03 a MIDI input was tracked
  through a rendering to audio, 2.8 points worse on clean MIDI than the recording's beats.)
- **Glissandi and very fast runs** come out as many short notes.
- **Repertoire:** solo piano. The training scores are ASAP's composers, PERiScoPe's pieces and
  Gangqinpu's training split (pop, folk, jazz and classical arrangements).
- **Not checked:** other instruments, other transcribers (beyond a Kong et al. robustness test),
  and notation conventions beyond Gangqinpu's (its test split is 58 pieces).

## License

No license has been chosen for these weights yet. The training data's own terms apply: MAESTRO
is CC BY-NC-SA 4.0, and ASAP and PianoCoRe have their own terms. Check those before any use
beyond research.
