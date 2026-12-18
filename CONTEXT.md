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
   dilated 1-D FrameNet probabilities `(T, 3)` plus unified candidate Peak extraction
   (envelope peaks with super-Gaussian center-of-mass refinement + frame-model S1 proposals).
3. **Beat Detection (`pcg.engine.detectors`)**: one `BeatDetector` seam with two
   sibling adapters:
   - `LearnedDetector`: heuristic-free named-feature S1 scoring lenses, cycle sequence DP,
     and cycle-conditioned learned S2 placement.
   - `HeuristicDetector`: standalone envelope-only fallback / baseline (never required by
     the learned path).
4. **State Timeline (`pcg.engine.timeline`)**: canonical non-overlapping `StateSpan`
   partition (`S1`, `systole`, `S2`, `diastole`), transient envelope edge alignment,
   and optional HF-noise repair with explicit beat provenance (`measured` vs `noise_repaired`).
5. **Metrics & Defects (`pcg.engine.metrics`, `pcg.engine.defects`)**: single-clock BPM,
   recovery window, HRR, HRV, and structural invariant verification.

## Domain Glossary

- **Phonocardiogram (PCG)**: Chest-microphone recording of heart sounds.
- **Peak**: A candidate heart sound timestamp proposed from the envelope or FrameNet.
- **Beat**: A Peak confirmed as a cardiac event (`S1` or `S2`), with numeric attribution
  and provenance (`measured` or `noise_repaired`).
- **State**: A half-open time span `[start, end)` carrying one cardiac meaning
  (`S1`, `systole`, `S2`, `diastole`, or transient `unknown`).
- **S1 / S2 / Systole / Diastole / Lone S1 / Pair**: Standard cardiac cycle events;
  a Lone S1 (missing inaudible S2 at high BPM) is a first-class valid cycle.
- **Scoring lens**: An independent evidence function contributing a named numeric score
  to each candidate Peak (primary S1 ensemble, frame log odds, spectral fingerprint,
  directional rhythm support).
- **Spectral fingerprint**: Recording-specific S1 vs S2 spectral contrast vector learned
  unsupervised from high-confidence detections within the same recording.
- **Recording / Analysis / Annotation / Defect / Disagreement**: Same strict definitions:
  Recordings are keyed by decoded audio fingerprint; Analyses are versioned library artifacts;
  Annotations are human-verified ground truth; Defects are algorithm invariant violations;
  Disagreements are differences between Analysis and Annotation.
