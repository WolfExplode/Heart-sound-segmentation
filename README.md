# Heartbeat BPM Analyzer

Turn a recording of a heartbeat into heart rate over time. The app finds every S1 and S2 heart
sound in a phonocardiogram (PCG), lets you review and correct them, and exports BPM and HRV.
It is built for recordings made with household microphones, including during exercise.

> Not a medical device. The results are estimates for personal and research use, not for diagnosis.

This is a clean rewrite of [bpm_analysis](https://github.com/WolfExplode/bpm_analysis), which keeps
the earlier engine, detector research and Springer 2015 comparisons. Terms such as Recording,
Analysis, Annotation, Lone S1 and Defect are defined in [CONTEXT.md](CONTEXT.md).

## Installation

Python 3.11 or newer, from the repository root:

```powershell
python -m pip install -e .
```

Add `.[dev]` for tests, `.[training]` for model fitting, or `.[build]` for the Windows executable.
Formats that libsndfile cannot read (m4a, mka and video files) also need
[FFmpeg](https://ffmpeg.org/) (`ffmpeg` and `ffprobe`) on your PATH.

## Using the app

```powershell
python -m pcg                 # run screen + workspace
python -m pcg app rec.wav     # open one recording in the workspace
```

**Run screen:** drop recordings or folders, pick the channel and number of parallel jobs, then Run.
Double-click a row to open it. "Write BPM to files" adds a `[start,min-maxbpm]` tag to the
filename and puts the BPM curve into the file itself, for programs such as [Tandem](https://github.com/WolfExplode/Tandem) to show. The sound, picture and dates
stay as they are. The curve is JSON in the Synopsis tag (an INFO entry in WAV, an IBPM tag in Opus), which HandBrake keeps if told to keep metadata. A synopsis of your own is never overwritten.
The tag buttons beside it (🏃 💦 ⭐ 🌟 at first) add that tag to the selected filenames, or remove it if they all
have it. **+** makes a button for any emoji or text; drag a button to move it, right-click it to delete it. Both kinds of rename take the recording's label file along.

**Workspace:** stacked lanes on one time axis: states (Analysis against Annotation), signal, heart
rate, HRV and optional debug traces. Hover a peak or state to see why it was labelled that way.

| Key | Action |
|---|---|
| Space / T | play or pause / switch between original and filtered audio, and stems once made |
| Click, left-drag / middle-drag, wheel | move or scrub the playhead / pan, zoom |
| Shift+drag / Shift+click | select a loop region / clear it |
| 1 / 2 | place S1 / S2 at the playhead |
| X or Del / F | delete / relabel S1 ↔ S2 |
| N + drag | Noisy: a heartbeat may be present but noise hides it |
| M + drag | No heartbeat audio: for example, the stethoscope was lifted |
| C | cut at the playhead: the recording is not continuous here. C on a cut removes it |
| ↑ / ↓ / → / ← + drag on the heart-rate graph | mark a rise / a fall / a plateau / none of them |
| A | replace the selected region with the algorithm's output |
| ] / [ | next / previous Defect or Disagreement |
| Ctrl+Z / Ctrl+Shift+Z / Ctrl+S | undo / redo / save the Annotation |
| Ctrl+R / Ctrl+Shift+R | re-run the recording / re-label only the selection |
| Ctrl+Shift+E / Ctrl+Shift+C | export / copy the visible window as text for an LLM |

Help → Keys lists the rest.

- **Re-label selection** analyzes the selection with 15 seconds of context on each side and replaces
  only the labels inside it. It is one undo step and is saved only with Ctrl+S.
- **Stems** splits the audio into S1, S2 and everything else, each with mute, solo and volume. It goes by the labels on
  screen and splits again when you correct them. The hole each heart sound leaves in everything else is filled with noise
  like that around it, so what you hear there during a beat is mostly made up. A murmur, a third or fourth heart sound or
  any other sound between S1 and S2 stays in everything else, and can still give away the rhythm. To save them, choose Split audio in Export
  (Ctrl+Shift+E) and tick the sounds you want, mixed into one WAV or one file each. The volumes set here are not applied.
- **Recovery starts** (the descending-curve button) measure heart-rate recovery from a marker to
  30 seconds and 1, 2, 3, 5, 10, 15, 20 and 30 minutes. Lines stop at missing data, at the next marker, or when BPM
  rises at least 5 above its low for 10 seconds.
- **Cuts** are for edited files, such as a video with a jump cut. Mark each one with C, then re-run with Ctrl+R: the
  stretches between cuts are analyzed as separate recordings, and no beat interval, BPM curve, HRV window, trend or
  recovery line crosses a cut. Re-running keeps labels you have saved or edited; only an untouched draft is renewed.
  Cuts are saved in the Annotation, and `analyze` reads them from there. An Analysis made with other cuts is **Stale**.
  A cut is accurate to 10 ms.
- **Annotations** are saved as `<recording>.annotation.json` beside the recording. For recordings in a
  protected folder (`inputs/` by default), Save asks where to put them. If another recording already uses
  that filename, the labels are saved as `<recording>.<format>.annotation.json` instead.
- **Analyses** are keyed by the decoded audio, so renaming a recording keeps its results. They live in
  `library/` in a checkout and `~/.pcg/library/` otherwise. Set `PCG_LIBRARY` or pass
  `--library PATH` before the command to change that. A **Stale** badge means the engine or its
  settings changed since the run; nothing re-runs until you ask.

## Command line

```powershell
python -m pcg label rec.mp4                       # all in one: analyze, put the BPM curve into the file and the BPM into its name
python -m pcg analyze inputs/ -j 8 --rename       # analyze, store in the library, tag filenames
python -m pcg export rec.wav --bpm-csv bpm.csv --summary summary.txt --chart bpm.png
python -m pcg export rec.wav --rr-csv beats.csv   # every S1-S1 interval, for other HRV tools
python -m pcg export rec.wav --trend-csv trend.csv # where the heart rate rises, stays level and falls, and the peak
python -m pcg compare-hrv inputs/ --match workout  # HRV of rises, falls and plateaus at the same BPM
python -m pcg inspect rec.wav --from 120 --to 126 # text dump of a window
python -m pcg reanalyze-range rec.wav --from 120 --to 126
python -m pcg separate rec.wav                    # split into S1.wav, S2.wav and rest.wav (everything else)
python -m pcg rename inputs/                      # tag filenames from existing Analyses
python -m pcg embed inputs/                       # put the BPM curve into the files themselves
```

`label` does the same as Run followed by "Write BPM to files", without opening the app, so it suits a button in a file
manager. It uses the saved Analysis if that is not stale.

`standby --pipe NAME` stays loaded, so that a file manager gets there sooner (Windows only). It takes messages such as
`{"do": "label", "id": "1", "paths": [...]}` on that named pipe and answers in lines of JSON. With `--window` it waits for
`{"do": "open", "paths": [...], "analyze": true}` and becomes the app's window. Both step aside when the code has changed.

Add `--source annotation` to `export` for the BPM curve of your corrected labels. The CSV also works
with the [Blender graphing project](https://github.com/WolfExplode/bpm_analysis/tree/7ee71df6c113560c272258663925d8e1670ad679/Blender%20BPM%20tool).
[tools/DOpus_bpm_analysis.js](tools/DOpus_bpm_analysis.js) is a Directory Opus button that opens the
selected files in the app.

## For agents and scripts

`query` prints one record per recording, as JSON (default) or CSV (`--format csv`). For example, the ten
highest heart rates among exercise recordings:

```powershell
python -m pcg query inputs/ --match exerci --match exertion --match workout --analyze -j 8 --top 10
```

- **Selection:** folders are searched recursively. `--match` is a case-insensitive regular expression tested
  against the filename and subfolders; repeat it to accept any of several (a `|` breaks under pyenv's
  `python.bat`). Pass `-` as the only path to read paths from stdin, one per line. The tool knows nothing about
  a recording except its name, so labels kept in a dataset's spreadsheet must be turned into paths first.
- **Running the engine:** by default `query` only reads existing results, and a recording without one has status
  `not_analyzed`. `--analyze` first runs those and replaces outdated Analyses. Each Analysis is stored in the library.
- **Window:** `--from SEC --to SEC` limits the statistics to part of each recording, for example the exercise
  before a recovery. `max_bpm_time_sec` says when the highest value occurred.
- **Output:** results go to stdout, progress and errors to stderr. Exit code 0 is success, 1 means some
  recordings have status `error` (the rest are still printed), and 2 means bad arguments.
  Selecting no recordings is not an error, but prints a warning.

The `query` JSON document is `{schema_version, window, counts, recordings}`. `counts` covers every selected recording,
even with `--top`. Each recording has all of these keys, `null` when unknown:

| Key | Meaning |
|---|---|
| `path`, `fingerprint`, `duration_sec` | the file, its audio identity and its length |
| `status` | `ok`, `no_bpm`, `not_analyzed` or `error` (explained in `error`) |
| `source` | `annotation` (labels saved by a person, used when present) or `analysis` (engine output). Force one with `--source` |
| `max_bpm`, `min_bpm`, `mean_bpm`, `max_bpm_time_sec`, `min_bpm_time_sec` | from the BPM curve, smoothed over about 3 seconds |
| `bpm_coverage` | fraction of the window with a known BPM that the detector does not doubt |
| `warnings` | reasons to doubt the numbers. An empty list is not proof that they are right |
| `confidence`, `stale`, `channel` | Analysis only: detector confidence from 0 to 1, whether the engine has changed since, and the channel used |

### Comparing HRV between parts of a recording

HRV falls as the heart rate rises, so `compare-hrv` only compares parts of a recording where they share a heart rate:

```powershell
python -m pcg compare-hrv inputs/ --match workout -j 4                    # JSON
python -m pcg compare-hrv inputs/ --match workout -j 4 --format csv       # one row per comparison
```

- **Selection, `--source`, output streams and exit codes** are those of `query`. It never runs the engine: use `analyze`
  first on recordings with status `not_analyzed`. `no_segments` means there was nothing to compare.
- **Segments** are the app's rises, falls and plateaus. Marks made by hand override the automatic ones, and `by_hand` says
  which is which. They are kept in the library, so use the library the marks were made in.
- **Comparisons**, each from `a` (earlier) to `b` (later): `fall_vs_plateau_after`, `rise_vs_fall_after`,
  `early_vs_late_plateau` (the same recovery) and `plateau_before_vs_after_effort`. Without a plateau marked by hand
  after a fall, the automatic level stretch is used, and `b_trend` is then `level`.
- **Matching:** windows of 40 beats that lie wholly inside a segment are compared within bands of 5 BPM. A comparison
  uses the median window of each band both sides have. `change_pct` is how much higher `b` is; `a_bpm` and `b_bpm` show
  how well the heart rates match, and `a_windows` and `b_windows` how much data there is. Windows overlap by 35 beats,
  so they are not independent.
- **Measures:** `rmssd` is the usual beat-to-beat figure, but noise often leaves none in exercise. `sdnn` is the spread
  around each window's own trend, so it is lower than the SDNN in other tools. It also holds slow swings in heart rate.
- **`result`** is `ok`, `no_shared_bpm` or `too_few_clean_beats_in_a`, `_b` or `_both`, for a segment that is too
  short (under about 50 beats) or too noisy.
- **Noise:** `a_noise_ms` and `b_noise_ms` estimate what timing errors alone would give, and
  `change_pct_without_noise` is the change after taking them out. Do not count a comparison with `warnings`, or one where
  the two changes differ much, as evidence.
- **`summary`** counts each recording once. Several recordings of one person are still one person, and the tool
  cannot tell. Movement, posture and breathing can also change HRV at the same heart rate.

PhysioNet-style WFDB records work too: give the `.hea` file or its folder. The signal must be named `PCG` or
`Digital_Stethoscope` and stored as 16- or 32-bit samples.

## How far to trust the results

- **S2 can be inaudible**, especially at high heart rates. Such a cycle is a *Lone S1*: its S2 state is
  placed from the rhythm, marked `nominal_s2`, and left out of new Annotations.
- **Gaps stay blank.** Where no usable beat is found for more than 4 seconds, the BPM curve, chart and CSV
  have no values.
- **Uncertain BPM is dashed.** Where the detector doubts its beats, usually because of handling noise or knocks, the
  curve is dashed and does not count towards the maximum, minimum, mean, CSV or `query` results. Recovery lines still
  use it, so that a brief doubtful stretch does not end them. If more than half of the curve is doubtful, all of
  it counts, and `query` says so. A solid line can still be wrong.
- **Rising and falling** heart rate is shaded orange and blue behind the curve. A rise or fall moves at least 20 BPM, at
  4 BPM a minute or faster, and mostly in one direction, so a heart rate that only wanders is not marked. A dip that
  is small next to the recording's whole BPM range does not end a rise. Mark one by hand with an arrow key and a drag:
  it replaces the automatic shading there, is drawn stronger and is saved at once with the recording's details, not in
  the Annotation. Ctrl+Z takes it back.
- **Plateaus** are stretches where the heart rate levels out. They are only ever marked by hand, with → and a drag, and
  are shaded green. The summary panel lists the BPM, typical RR deviation and time from the peak of each, for example to
  compare 100 BPM right after a recovery with 100 BPM later on. A plateau needs at least 20 clean beats. Two plateaus that
  touch become one; leave a gap to compare them.
- **RR deviation** is how the app shows HRV: how much longer or shorter each beat interval is than expected at the heart
  rate around it. It has its own lane, in ms, with longer above zero and shorter below. Point at a beat to read its
  interval, the expected one and the difference in percent. It comes from your labels once those are saved or edited, else
  from the Analysis.
  - The expected interval is the median of the 8 intervals before and the 8 after, so a steadily rising or falling heart
    rate adds nothing. Breathing stays in. Swings slower than about 17 beats are partly or wholly taken out.
  - **Typical RR deviation** in the summary panel is the median size, early or late: half of the beats are closer to the
    expected interval than this. *From timing noise alone* is what errors in timing the sounds would give with a perfectly
    regular heart. If the two are close, the variation is not measurable, which is common in exercise.
  - Beats that do not fit the local rhythm (over 25% off), or that the detector doubts, are left blank, as are the first
    and last four of each continuous stretch.
- **Before / after the peak** is off until you turn it on in the heart-rate legend. It marks the highest heart rate, brief
  spikes aside; holding the right mouse button then also shows the time before or after it. HRV at the same BPM tends to be
  lower after a hard effort than before. A recording without a clear rise or fall has no peak.
- **HRV** comes from S1-S1 intervals, not from an ECG's R-R intervals, so report it as PCG-derived. Each S1 is
  timed against the sound of the beats around it. Intervals that do not fit the local rhythm, or sit where the
  detector doubts its beats, are left out, however much of the recording that is. Real irregular beats are left out
  too, so do not use these figures to judge arrhythmia.
- **S1-S2 deviation** is how much longer or shorter the time from S1 to the S2 of one beat (systole) is than expected at its
  heart rate, in a lane of its own. Expected is `399 − 1.35 × BPM` ms, the same for every recording, so recordings can be
  compared and slow changes show, for example over an effort.
  - The formula is the S1 and systole lengths in 3,101 expert-reviewed recordings of children (CirCor), and fits adults too:
    on 83 labelled recordings it was within 8 ms in the median at any rate from 45 to 190 BPM. One person or microphone is
    typically 15 ms off, and one in ten over 30 ms, so a graph wholly above or below zero is common and not by itself a finding.
  - *Against the formula* in the summary panel is the middle deviation with its sign. *Typical beat-to-beat deviation* is
    against the 8 timed beats before and after instead, so only quick variation counts.
  - Beats vary by only a few ms, so S2 must be timed very precisely. A beat is left blank if its S2 is inaudible, if either
    sound does not match those of the beats around it, or if it is over 25% off from them. That can be most beats of a fast
    or noisy recording. The summary panel shows the share that could be timed.
  - **Can beat-to-beat be trusted?** times the beats again on the low and on the high part of the sounds alone, and
    compares. An agreement of 0.6 or more means real variation, under 0.3 mostly timing error. A long recording is checked
    on a sample of 500 beats. It cannot tell when a sound changes its shape, which can look like a change in timing, and
    it says nothing about the formula.
- **SDNN, RMSSD, pNN50, LF and HF** are no longer shown in the app, but are still in `export --summary` and
  `compare-hrv`, to compare with other tools and studies.
- **SDNN, RMSSD, pNN50 and the mean interval** are computed over five minutes. A longer recording gives the average
  of its five-minute segments, a shorter one a single figure for all of it. A segment needs 20 intervals covering
  80% of it, or it is left out. Compare figures only between segments of similar length.
- **RMSSD, RMSSDc and pNN50 leave out badly timed beats.** Noise shifts where a sound seems to be, and a few shifted
  beats are enough to multiply RMSSD. A beat whose expected timing error is over 1 ms is not used. If that leaves less
  than half of the beat pairs, no value is given. The interval export keeps these beats, so RMSSD computed from it in
  another tool can come out higher.
- **RMSSDc** is RMSSD divided by the mean interval in seconds, over 40-beat windows, as is the SDNN curve.
  LF/HF needs two minutes of clean data.
- **Your labels** give the HRV in the summary panel once they are saved or edited, and in
  `export --source annotation`.

Typical (median) error against a simultaneous ECG, in people the models never trained on. The settings above
were chosen on other people.

| Recordings | SDNN | RMSSD | LF | HF |
|---|---:|---:|---:|---:|
| Below 100 BPM, 60 s | 1.3% | 2.0% | | |
| 100 BPM and above, 60 s | 7.5% | 20% | | |
| Healthy adults before and after exercise, 30 s | 9.5% | 46% | | |
| Rest and exercise, 120 s | | | 2.0% | 19% |

RMSSD is scored only where it is given: about half to two thirds of these stretches. At 100 BPM and above, a third of
the values were still off by more than half, so **single RMSSD values from exercise are not reliable, and neither is
HF**. Both sets are mainly or wholly healthy people, and
stretches where the ECG rhythm was unsteady were not scored.

## Benchmarks

F1 in percent, matching each beat within 100 ms (`python -m benchmarking.run_benchmark`):

| Recordings the models never saw | Files | S1, all beats | S1, average file | S2, all beats |
|---|---:|---:|---:|---:|
| Manual, held out | 25 | 99.72 | 99.19 | not checked by hand |
| Manual, held out, unseen source | 17 | 99.74 | 99.33 | not checked by hand |
| CirCor, unseen patients (children) | 769 | 97.35 | 95.80 | 97.26 |
| PhysioNet 2016, unseen hospitals (mostly adults) | 527 | 96.43 | 96.63 | 93.19 |
| PASCAL A+B | 105 | 82.47 | 85.46 | no labels scored |
| EPHNOGRAM final test, rest and exercise | 32 | 99.64 | 99.44 | no labels scored |
| SensSmartTech final test, before and after exercise | 178 | 99.96 | 99.97 | no labels scored |

Heart rate is easier than labelling, because swapping S1 and S2 keeps the rhythm. Over 10-second windows
the BPM is within 5 of the reference in 97.9% of CirCor windows, 96.7% of PhysioNet 2016
windows, 96.7% of PASCAL windows and 99.8% of EPHNOGRAM
and all SensSmartTech final test windows.

The warning, given when the BPM is implausible or the detector is unsure of its labels, still misses bad results. Of the recordings whose S1 score was below 80%, it caught
24 of 36 in CirCor, 24 of 32 in PhysioNet 2016 and 1 of 18 in PASCAL. It also warned about 14% of the good CirCor
recordings and 11% of the good PhysioNet ones. Look at the labels before relying on a recording.

Results vary by hospital and device. PhysioNet set A scores 99.5 for S1 and 98.6 for S2, but set F only 86.6 and
75.2, often because S2 is labelled as an extra S1 and the heart rate doubles.

Expect scores nearer PASCAL's on short or unfamiliar recordings. The manual recordings resemble the
training data, and their labels began as algorithm output, so those scores are optimistic. The
[benchmark guide](benchmarking/README.md) explains the cohorts, and
[baseline.json](benchmarking/baseline.json) holds the full results.

## Architecture

The engine (`pcg/engine/`) is pure in-memory NumPy/SciPy computation (`AudioSignal`
in, immutable `EngineResult` out) with zero disk I/O, zero subprocesses, zero
UI/presentation imports, and zero English tooltip prose on the hot path. Every
architectural boundary is enforced statically (AST) and dynamically (fresh
interpreter) by `tests/test_engine_boundary.py`.

```text
pcg/
  audio.py                  Single audio decoder (soundfile + ffmpeg + WFDB, no pydub) & Recording fingerprint
  annotation.py             Canonical Annotation (.annotation.json) & pure span edits
  analysis.py               Library (.analysis.zip) persistence, code_fingerprint (.py + .npz), config codec
  batch.py                  Parallel batch runner & BPM filename tags
  cli.py                    python -m pcg label | analyze | query | compare-hrv | reanalyze-range | inspect | export | rename | embed | app
  clock.py                  hh:mm:ss.xxx time formatting
  context.py                Plain-text window dump for inspection
  embed.py                  The BPM curve in a recording's own metadata
  export.py                 Non-GUI BPM CSV & text summary export
  label.py                  Analyze, embed and rename in one step, for file managers
  standby.py                Processes that stay loaded for a file manager
  pipe.py                   The named pipe they listen to
  deferred_scipy.py         Loads SciPy after the window appears
  hrv_compare.py            HRV of one part of a Recording against another at the same BPM
  query.py                  Heart rate per Recording as JSON or CSV, for agents and scripts
  reanalysis.py             Selected-range reanalysis on in-memory AudioSignal
  interval_deviation.py     RR and S1-S2 deviation: each interval against the one expected at its heart rate
  recording_metadata.py     Per-recording person/recovery metadata sidecars
  recovery_reference.py     Seated HR recovery reference approximation
  engine/
    config.py               Typed, stage-scoped frozen dataclasses ONLY (EngineConfig + flat-dict codec)
    types.py                Immutable inter-stage records (AudioSignal, ConditionedSignal, DetectionResult, ...)
    physiology.py           Expected systole and diastole at a heart rate, for display
    math_utils.py           Linear interpolation, MAD filtering, Gaussian smoothing
    signal.py               AudioSignal -> ConditionedSignal (envelopes, noise floor, HF spans, 100 Hz spectrogram)
    models/                 FrameNet, two averaged networks: S1 / systole / S2 / diastole probabilities, 100 per second, and its weights
    beats.py                Beats and the state timeline from the decoded cycles; checks each S2 is audible
    beat_timing.py            Times each S1 finely, for HRV
    cycle_path.py           The decoder: best chain of cardiac cycles with a gradually changing tempo
    metrics.py              Single-clock BPM belief (blank across gaps), recovery window, HRV
    defects.py              Structural invariant checks & the warning for implausible BPM or unsure labels
    pipeline.py             Composable stage runner (Pipeline, run_analysis, EngineResult)
  present/                  Headless presentation layer (never imported by engine)
    explain.py              On-demand hover tooltips formatted from numeric BeatAttribution scores
    gaps.py                 Display-only large-gap / quiet-window overlays (owns GapOverlayConfig)
    traces.py               Self-describing workspace Trace catalog
  app/                      PySide6 + PyQtGraph desktop run screen & annotation workspace
training/                   End-to-end training from canonical .annotation.json, CirCor train split, EPHNOGRAM development people & PhysioNet sets B, D, E
benchmarking/               Manual, CirCor unseen, PhysioNet 2016, PASCAL A+B, EPHNOGRAM (ECG reference), and structural defect benchmarks
tools/                      Directory Opus button that opens the selection in the app
tests/                      AST + runtime boundary tests, engine, CLI, and offscreen Qt tests
```

## Development

```powershell
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check .
python -m benchmarking.run_benchmark --jobs 10
```

See [benchmarking](benchmarking/README.md) and [training](training/README.md).

## Data credits

The models are trained partly on EPHNOGRAM and PhysioNet 2016 (below) and the
[CirCor DigiScope Phonocardiogram Dataset 1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
(Oliveira et al., PhysioNet), used under the
[Open Data Commons Attribution License](https://opendatacommons.org/licenses/by/1-0/). The benchmark also uses the
[PhysioNet/CinC Challenge 2016](https://physionet.org/content/challenge-2016/1.0.0/) (Liu et al.),
[PASCAL Classifying Heart Sounds Challenge 2011](http://www.peterjbentley.com/heartchallenge/) recordings
(Bentley et al.) and
[EPHNOGRAM 1.0.0](https://physionet.org/content/ephnogram/1.0.0/) (Kazemnejad et al., PhysioNet), whose ECG
provides the reference beats and some of the training labels. None of these datasets is included in this repository.

## Windows executable

```powershell
python -m pip install -e ".[build]"
python -m PyInstaller packaging/BPM_Analyzer.spec --noconfirm
```

This writes a single windowed `dist/BPM_Analyzer.exe`. Launched with no arguments it opens
the workspace, and it also accepts the CLI commands (`BPM_Analyzer.exe analyze rec.wav`).
The workspace runs each analysis as a child process: frozen, that child is the exe itself
called as `BPM_Analyzer.exe -m pcg ...`, which `packaging/launcher.py` forwards to the CLI.
Engine `.py` sources and `.npz` models are bundled as data because `code_fingerprint`
re-reads them, so Analyses made by the exe and by `python -m pcg` share one staleness check.
