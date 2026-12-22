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
  protected folder (`inputs/` by default), Save asks where to put them.
- **Analyses** are keyed by the decoded audio, so renaming a recording keeps its results. They live in
  `library/` in a checkout and `~/.pcg/library/` otherwise. Set `PCG_LIBRARY` or pass
  `--library PATH` before the command to change that. A **Stale** badge means the engine or its
  settings changed since the run; nothing re-runs until you ask.

## Command line

```powershell
python -m pcg analyze inputs/ -j 8 --rename       # analyze, store in the library, tag filenames
python -m pcg export rec.wav --bpm-csv bpm.csv --summary summary.txt --chart bpm.png
python -m pcg inspect rec.wav --from 120 --to 126 # text dump of a window
python -m pcg reanalyze-range rec.wav --from 120 --to 126
python -m pcg rename inputs/                      # tag filenames from existing Analyses
```

Add `--source annotation` to `export` for the BPM curve of your corrected labels. The CSV also works
with the [Blender graphing project](https://github.com/WolfExplode/bpm_analysis/tree/7ee71df6c113560c272258663925d8e1670ad679/Blender%20BPM%20tool).
[tools/DOpus_bpm_analysis.js](tools/DOpus_bpm_analysis.js) is a Directory Opus button that opens the
selected files in the app.

## How far to trust the results

- **S2 can be inaudible**, especially at high heart rates. Such a cycle is a *Lone S1*: its S2 state is
  placed from the expected timing, marked `nominal_s2`, and left out of new Annotations.
- **HRV** uses only intervals between two measured beats that fit the local rhythm. Windows with
  under 80% usable intervals are blank, and LF/HF needs two minutes of clean data. S1 timing error
  still inflates beat-to-beat measures such as RMSSD in noisy recordings.
- **RMSSDc** is RMSSD divided by the mean interval in seconds.

## Benchmarks

F1 in percent, matching each beat within 100 ms (`python -m benchmarking.run_benchmark`):

| Recordings the models never saw | Files | S1, all beats | S1, average file | S2, all beats |
|---|---:|---:|---:|---:|
| Manual, held out | 26 | 99.81 | 99.38 | not checked by hand |
| Manual, held out, unseen source | 18 | 99.81 | 99.45 | not checked by hand |
| CirCor, unseen subjects | 862 | 97.06 | 95.30 | 97.01 |
| PASCAL A+B | 105 | 82.08 | 85.21 | no labels scored |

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
  audio.py                  Single audio decoder (soundfile + ffmpeg, no pydub) & Recording fingerprint
  annotation.py             Canonical Annotation (.annotation.json) & pure span edits
  analysis.py               Library (.analysis.zip) persistence, code_fingerprint (.py + .npz), config codec
  batch.py                  Parallel batch runner & BPM filename tags
  cli.py                    python -m pcg analyze | reanalyze-range | inspect | export | rename | app
  clock.py                  hh:mm:ss.xxx time formatting
  context.py                Plain-text window dump for inspection
  export.py                 Non-GUI BPM CSV & text summary export
  reanalysis.py             Selected-range reanalysis on in-memory AudioSignal
  recording_metadata.py     Per-recording person/recovery metadata sidecars
  recovery_reference.py     Seated HR recovery reference approximation
  engine/
    config.py               Typed, stage-scoped frozen dataclasses ONLY (EngineConfig + flat-dict codec)
    types.py                Immutable inter-stage records (AudioSignal, ConditionedSignal, ProposalSet, ...)
    physiology.py           Weissler systole/diastole interval bounds
    math_utils.py           Dense rasters, linear interpolation, MAD filtering, Gaussian smoothing
    signal.py               AudioSignal -> ConditionedSignal (envelopes, noise floor, HF spans, 100 Hz spectrogram)
    proposals.py            Unified candidate Peak extraction (envelope CoM + FrameNet injection)
    models/                 Schema-validated ModelBundle (feature_names + schema_version), FrameNet, HistGB trees
    detectors/
      protocol.py           Single BeatDetector seam
      learned/              S1 scoring lenses, cycle sequence DP, cycle-conditioned S2 regressor
      heuristic/            Quarantined standalone zero-ML BeatDetector adapter
    timeline/               Canonical StateTimeline (UNKNOWN margins), transient bounds, HF-noise repair + reconciliation
    metrics.py              Single-clock BPM belief, recovery window, HR trends, HRR, HRV
    defects.py              Structural invariant checks & post-hoc BPM plausibility gate
    pipeline.py             Composable stage runner (Pipeline, run_analysis, EngineResult)
  present/                  Headless presentation layer (never imported by engine)
    explain.py              On-demand hover tooltips formatted from numeric BeatAttribution scores
    gaps.py                 Display-only large-gap / quiet-window overlays (owns GapOverlayConfig)
    traces.py               Self-describing workspace Trace catalog
  app/                      PySide6 + PyQtGraph desktop run screen & annotation workspace
training/                   End-to-end training from canonical .annotation.json & CirCor train split
benchmarking/               Manual, CirCor unseen, PASCAL A+B, and structural defect benchmarks
tools/                      Directory Opus button that opens the selection in the app
tests/                      AST + runtime boundary tests, schema tests, engine, CLI, and offscreen Qt tests
```

## Development

```powershell
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check .
python -m benchmarking.run_benchmark --jobs 10
```

See [benchmarking](benchmarking/README.md) and [training](training/README.md).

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
