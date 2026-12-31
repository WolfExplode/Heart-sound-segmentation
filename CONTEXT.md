# Heartbeat BPM Analyzer — Domain & Architecture Context

The engine detects heart sounds in phonocardiograms (PCGs), classifies S1 and S2,
builds a canonical cardiac-state timeline, and derives single-clock BPM and HRV metrics.
The pipeline is pure in-memory NumPy/SciPy computation (`AudioSignal` in, typed
`EngineResult` out) with zero disk I/O, zero subprocesses, and zero UI prose.

"The library" that holds cardiology info if agent self knowledge is not sufficient. C:\Users\WXP\Documents\GitHub\cardiology-research-library

## Architecture Stages

1. **Conditioning (`pcg.engine.signal`)**: `AudioSignal -> ConditionedSignal` (hum notch,
   bandpass, Hilbert envelopes, HF noise envelope & segments, dynamic noise floor, and
   100 Hz log-power spectrogram computed once and frozen).
2. **State probabilities (`pcg.engine.models`)**: FrameNet, two averaged 1-D U-Nets, gives every 10 ms frame a
   probability of S1, systole, S2 and diastole, `(T, 4)`.
3. **Beat Detection (`pcg.engine.beats`, `pcg.engine.cycle_path`)**: finds the chain of S1 -> systole ->
   S2 -> diastole cycles that best fits those probabilities while the tempo changes gradually. The start and
   end of every sound in that chain become the canonical `StateTimeline`, and each S2 the envelope shows is
   inaudible is marked `nominal_s2`.
4. **Metrics & Defects (`pcg.engine.metrics`, `pcg.engine.defects`)**: single-clock BPM
   (blank across gaps), recovery window, HRV (from S1 times refined by `pcg.engine.beat_timing`), and structural
   invariant verification.

## Domain Glossary

### Signal and detection

- **Phonocardiogram (PCG)**: A chest-microphone recording of heart sounds, here usually from
  consumer equipment rather than clinical hardware.
- **Peak**: A candidate heart sound at one instant, before any meaning is assigned.
- **Beat**: A Peak confirmed as an `S1` or `S2`, with numeric attribution. Every Beat is a Peak; not every Peak becomes a Beat.
- **Noise**: The verdict on a Peak that is not a heart sound. Distinct from a Noisy span and from
  measured background noise.
- **State**: A half-open time span `[start, end)` carrying one cardiac meaning (`S1`, `systole`,
  `S2`, `diastole`). A Peak says "S1 at this instant"; a State says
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
  from the rhythm with source `nominal_s2`; in an Annotation it is an S1 followed by an S1.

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
- **Cut**: An instant in an Annotation at which the Recording is not continuous, such as a jump cut in a video. The
  engine treats the stretches on either side as separate recordings, and nothing is measured across it.
- **Trend**: Whether the heart rate is rising, level or falling over a stretch of a Recording. Measured from the
  smoothed BPM curve alone; unlike a State it says nothing about single beats.
- **Plateau**: A stretch, marked by hand, where the heart rate has levelled out, such as after a recovery. Its HRV can be
  compared with that of another Plateau at the same BPM.
- **RR deviation**: How much longer (+) or shorter (−) one S1-S1 interval is than expected at the heart rate around it. The
  app shows HRV this way. Not the difference between one interval and the next.
- **S1-S2 deviation**: How much longer (+) or shorter (−) the time from an S1 to the audible S2 of its Pair is than a formula
  of the heart rate gives, the same formula for every Recording.
- **Defect**: A place where an Analysis breaks one of the engine's own invariants. Found without
  ground truth, and always the engine's fault.
- **Disagreement**: A difference between an Analysis and an Annotation. Not necessarily the engine's fault.
