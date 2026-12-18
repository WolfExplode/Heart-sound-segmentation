# Heartbeat BPM Analyzer (v3 Clean-Slate Architecture)

Analyze phonocardiogram (PCG) heart sound recordings, label S1 and S2 cardiac
states, inspect diagnostic traces, and export single-clock BPM and HRV curves.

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
      learned/              Heuristic-free S1 scoring lenses, cycle sequence DP, cycle-conditioned S2 regressor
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
benchmarking/               Manual (all + held-out), CirCor unseen, PASCAL A+B, and structural defect benchmarks
tests/                      AST + runtime boundary tests, schema tests, engine, CLI, and offscreen Qt tests
```

## Benchmarks vs. Original Engine

All models in `pcg/engine/models/` (`frame_model.npz`, `s1_scorer.npz`, `s2_regressor.npz`)
were trained cleanly from scratch using canonical `.annotation.json` annotations (75% split,
4-fold source-grouped OOF) and the 1,000-file CirCor training split—strictly holding out
all 27 Manual held-out files, all 862 CirCor unseen-subject recordings, and all 105 PASCAL
A+B recordings. No Pass 1 / Pass 2 heuristic runs on the learned path.

| Benchmark | Original Engine | B1: Heuristic (0-ML) | B2: FrameNet + DP | **B3: Full Learned (v3)** | **% of Original** |
|---|---:|---:|---:|---:|---:|
| **Manual (107) S1 @100ms** | 99.684% | 88.200% | 99.724% | **99.786%** | **100.10%** |
| **Manual (107) S1 @60ms** | 99.621% | 88.014% | 99.653% | **99.726%** | **100.11%** |
| **Manual (107) S2 @100ms** | 99.373% | 83.763% | 99.426% | **99.353%** | **99.98%** |
| **Manual Held-Out (27) S1 @100ms** | 99.776% | 87.773% | 99.085% | **99.295%** | **99.52%** |
| **Manual Held-Out (27) S1 @60ms** | 99.713% | 87.618% | 98.960% | **99.185%** | **99.47%** |
| **CirCor Unseen (862) S1 @100ms** | 96.253% | 70.211% | 96.793% | **97.056%** | **100.83%** |
| **CirCor Unseen (862) S1 @60ms** | 95.236% | 69.131% | 95.731% | **96.023%** | **100.83%** |
| **CirCor Unseen (862) S2 @100ms** | 94.629% | 64.905% | 96.507% | **97.010%** | **102.52%** |
| **CirCor Unseen (862) S2 @60ms** | 93.034% | 61.149% | 95.272% | **96.461%** | **103.68%** |
| **PASCAL A+B (105) S1 @100ms** | 82.640% | 79.031% | 82.075% | **82.082%** | **99.32%** |
| **PASCAL A+B (105) S1 @60ms** | 81.926% | 78.776% | 81.604% | **81.490%** | **99.47%** |
| **Structural Defects (107 Manual)** | 116 cov + 19 swaps | **0** | **0** | **0** | **Eliminated** |

## Installation & Usage

```powershell
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check pcg benchmarking training tests
```

```powershell
python -m pcg                                    # Launch desktop workspace
python -m pcg analyze inputs/ -j 8               # Analyze recordings into library/
python -m pcg export rec.wav --bpm-csv bpm.csv   # Export BPM CSV
python -m pcg inspect rec.wav --from 10 --to 20  # Text dump of a window
python -m benchmarking.run_benchmark --jobs 10   # Run full benchmark suite
```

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
