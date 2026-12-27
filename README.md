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
Formats that libsndfile cannot read (m4a and video files) also need
[FFmpeg](https://ffmpeg.org/) (`ffmpeg` and `ffprobe`) on your PATH.

## Using the app

```powershell
python -m pcg                 # run screen + workspace
python -m pcg app rec.wav     # open one recording in the workspace
```

**Run screen:** drop recordings or folders, pick the channel and number of parallel jobs, then Run.
Double-click a row to open it. "Write BPM into filenames" adds a `[start,min-maxbpm]` tag.

**Workspace:** stacked lanes on one time axis: states (Analysis against Annotation), signal, heart
rate, HRV and optional debug traces. Hover a peak or state to see why it was labelled that way.

| Key | Action |
|---|---|
| Space / T | play or pause / switch between original and filtered audio |
| Click, left-drag / middle-drag, wheel | move or scrub the playhead / pan, zoom |
| Shift+drag / Shift+click | select a loop region / clear it |
| 1 / 2 | place S1 / S2 at the playhead |
| X or Del / F | delete / relabel S1 ↔ S2 |
| N + drag | Noisy: a heartbeat may be present but noise hides it |
| M + drag | No heartbeat audio: for example, the stethoscope was lifted |
| A | replace the selected region with the algorithm's output |
| ] / [ | next / previous Defect or Disagreement |
| Ctrl+Z / Ctrl+Shift+Z / Ctrl+S | undo / redo / save the Annotation |
| Ctrl+R / Ctrl+Shift+R | re-run the recording / re-label only the selection |
| Ctrl+Shift+E / Ctrl+Shift+C | export / copy the visible window as text for an LLM |

Help → Keys lists the rest.

- **Re-label selection** analyzes the selection with 15 seconds of context on each side and replaces
  only the labels inside it. It is one undo step and is saved only with Ctrl+S.
- **Recovery starts** (the descending-curve button) measure heart-rate recovery from a marker to
  30 seconds and 1, 2, 3, 5, 10, 15, 20 and 30 minutes. Lines stop at missing data, at the next marker, or when BPM
  rises at least 5 above its low for 10 seconds.
- **Annotations** are saved as `<recording>.annotation.json` beside the recording. For recordings in a
  protected folder (`inputs/` by default), Save asks where to put them. If another recording already uses
  that filename, the labels are saved as `<recording>.<format>.annotation.json` instead.
- **Analyses** are keyed by the decoded audio, so renaming a recording keeps its results. They live in
  `library/` in a checkout and `~/.pcg/library/` otherwise. Set `PCG_LIBRARY` or pass
  `--library PATH` before the command to change that. A **Stale** badge means the engine or its
  settings changed since the run; nothing re-runs until you ask.

## Command line

```powershell
python -m pcg analyze inputs/ -j 8 --rename       # analyze, store in the library, tag filenames
python -m pcg export rec.wav --bpm-csv bpm.csv --summary summary.txt --chart bpm.png
python -m pcg export rec.wav --rr-csv beats.csv   # every S1-S1 interval, for other HRV tools
python -m pcg inspect rec.wav --from 120 --to 126 # text dump of a window
python -m pcg reanalyze-range rec.wav --from 120 --to 126
python -m pcg rename inputs/                      # tag filenames from existing Analyses
```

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

The JSON document is `{schema_version, window, counts, recordings}`. `counts` covers every selected recording,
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
- **HRV** comes from S1-S1 intervals, not from an ECG's R-R intervals, so report it as PCG-derived. Each S1 is
  timed against the sound of the beats around it. Intervals that do not fit the local rhythm, or sit where the
  detector doubts its beats, are left out, however much of the recording that is. Real irregular beats are left out
  too, so do not use these figures to judge arrhythmia.
- **SDNN, RMSSD, pNN50 and the mean interval** are computed over five minutes. A longer recording gives the average
  of its five-minute segments, a shorter one a single figure for all of it. A segment needs 20 intervals covering
  80% of it, or it is left out. Compare figures only between segments of similar length.
- **RMSSDc** is RMSSD divided by the mean interval in seconds, over 40-beat windows, as is the SDNN curve.
  LF/HF needs two minutes of clean data.
- **Your labels** give the HRV in the summary panel once they are saved or edited, and in
  `export --source annotation`. The HRV curves always show the Analysis.

Typical (median) error against a simultaneous ECG, in people the models never trained on. The settings above
were chosen on other people.

| Recordings | SDNN | RMSSD | LF | HF |
|---|---:|---:|---:|---:|
| At rest, 60 s | 1.2% | 2.7% | | |
| Exercise, 60 s | 5.7% | 35% | | |
| Healthy adults before and after exercise, 30 s | 7.2% | 38% | | |
| Rest and exercise, 120 s | | | 2.0% | 19% |

So **RMSSD and HF from exercise recordings are not reliable**. Both sets are mainly or wholly healthy people, and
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
  cli.py                    python -m pcg analyze | query | reanalyze-range | inspect | export | rename | app
  clock.py                  hh:mm:ss.xxx time formatting
  context.py                Plain-text window dump for inspection
  export.py                 Non-GUI BPM CSV & text summary export
  query.py                  Heart rate per Recording as JSON or CSV, for agents and scripts
  reanalysis.py             Selected-range reanalysis on in-memory AudioSignal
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
