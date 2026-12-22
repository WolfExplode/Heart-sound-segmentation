# Heartbeat BPM Analyzer — Domain & Architecture Context

The engine detects heart sounds in phonocardiograms (PCGs), classifies S1 and S2,
builds a canonical cardiac-state timeline, and derives single-clock BPM and HRV metrics.
The pipeline is pure in-memory NumPy/SciPy computation (`AudioSignal` in, typed
`EngineResult` out) with zero disk I/O, zero subprocesses, and zero UI prose.

## Architecture Stages

1. **Conditioning (`pcg.engine.signal`)**: `AudioSignal -> ConditionedSignal` (hum notch,
   bandpass, Hilbert envelopes, HF noise envelope & segments, dynamic noise floor, and
   100 Hz log-power spectrogram computed once and frozen).
2. **Acoustic Evidence & Proposals (`pcg.engine.models`, `pcg.engine.proposals`)**:
   1-D U-Net FrameNet probabilities `(T, 3)` plus unified candidate Peak extraction
   (envelope peaks with super-Gaussian center-of-mass refinement + frame-model S1 proposals).
3. **Beat Detection (`pcg.engine.detectors`)**: one `BeatDetector` seam with two
   sibling adapters:
   - `LearnedDetector`: named-feature S1 scoring lenses, cycle sequence DP, removal of S2s decoded as extra S1s,
     and cycle-conditioned learned S2 placement.
   - `HeuristicDetector`: standalone envelope-only fallback / baseline (never required by
     the learned path).
4. **State Timeline (`pcg.engine.timeline`)**: canonical non-overlapping `StateSpan`
   partition (`S1`, `systole`, `S2`, `diastole`), transient envelope edge alignment,
   and optional HF-noise repair with explicit beat provenance (`measured` vs `noise_repaired`).
5. **Metrics & Defects (`pcg.engine.metrics`, `pcg.engine.defects`)**: single-clock BPM
   (blank across gaps), recovery window, HRV, and structural invariant verification.

## Domain Glossary

### Signal and detection

- **Phonocardiogram (PCG)**: A chest-microphone recording of heart sounds, here usually from
  consumer equipment rather than clinical hardware.
- **Peak**: A candidate heart sound at one instant, before any meaning is assigned.
- **Beat**: A Peak confirmed as an `S1` or `S2`, with numeric attribution and provenance
  (`measured` or `noise_repaired`). Every Beat is a Peak; not every Peak becomes a Beat.
- **Noise**: The verdict on a Peak that is not a heart sound. Distinct from a Noisy span and from
  measured background noise.
- **State**: A half-open time span `[start, end)` carrying one cardiac meaning (`S1`, `systole`,
  `S2`, `diastole`, or transient `unknown`). A Peak says "S1 at this instant"; a State says
  "S1 during this window".

### Heart sounds and the cardiac cycle

- **S1**: The mitral and tricuspid valves closing as the ventricles contract. Louder and lower in
  frequency than S2, and the anchor of every cycle.
- **S2**: The aortic and pulmonary valves closing at the end of systole. Softer and higher in
  frequency; it can vanish at high heart rates.
- **Systole**: S1 to S2. Its duration changes little with heart rate.
- **Diastole**: S2 to the next S1. It shortens sharply as heart rate rises.
- **Pair**: An S1 and the audible S2 of the same cycle.
- **Lone S1**: An S1 whose S2 is inaudible. A valid outcome, not a degraded one. Its S2 State is placed
  from expected timing with source `nominal_s2`; in an Annotation it is an S1 followed by an S1.

### Evidence

- **Scoring lens**: An independent evidence function contributing a named numeric score to each
  candidate Peak (primary S1 ensemble, frame log odds, spectral fingerprint, directional rhythm).
- **Spectral fingerprint**: The S1 vs S2 spectral contrast of one recording, learned unsupervised
  from its own high-confidence detections. Not the audio fingerprint that identifies a Recording.

### Results and ground truth

- **Recording**: One audio file, identified by a fingerprint of its decoded samples, never by its
  filename. Re-encoding, resampling or trimming makes a different Recording.
- **Analysis**: The saved result of one engine run with the parameters that produced it. It becomes
  **stale** when the parameters or engine change, and is re-run only on request.
- **Annotation**: The human-verified heart sounds of one Recording, the project's only ground truth.
  It may start as a copy of an Analysis, but re-running the engine never changes it. It stores S1,
  S2, Noisy and No-heartbeat spans; systole and diastole are the gaps between them.
- **Noisy span**: Part of an Annotation where noise hides the heart sounds. Excluded from BPM and scoring.
- **No-heartbeat span**: Part of an Annotation without heartbeat audio, for example a lifted
  stethoscope. A beat detected there counts as an error.
- **Defect**: A place where an Analysis breaks one of the engine's own invariants. Found without
  ground truth, and always the engine's fault.
- **Disagreement**: A difference between an Analysis and an Annotation. Not necessarily the engine's fault.
