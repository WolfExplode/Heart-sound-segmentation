# Benchmarking

```powershell
python -m benchmarking.run_benchmark --jobs 10 --output outputs/after.json --baseline benchmarking/baseline.json
python -m benchmarking.run_benchmark --final-test                              # also the final-test people
```

[baseline.json](baseline.json) holds the results of the bundled models. Replace it when you accept a change.

| Cohort | What it tells you |
|---|---|
| Manual, all | Includes training recordings, so use it only to spot regressions |
| Manual, held out | Recordings the models never saw |
| Manual, held out, unseen source | The same, without uploaders or series that appear in training |
| CirCor, unseen patients | Public clinical recordings of patients not in training, including those listed under two IDs |
| PhysioNet 2016, unseen hospitals | Sets A, C and F: mostly adult clinical recordings from sources never trained on. The only check on adult S2 timing |
| PASCAL A+B | A dataset never used in training; the best check on unfamiliar audio |
| EPHNOGRAM, development | Rest, cycling, walking and treadmill tests, with beats taken from a simultaneous ECG. The models train on these people, so use it only to spot regressions |
| EPHNOGRAM, final test | The same for other people. Scored only with `--final-test` |
| SensSmartTech, development | Healthy adults before and after exercise, with beats taken from a simultaneous ECG. Never used in training |
| SensSmartTech, final test | The same for other people. Scored only with `--final-test` |

**Pooled F1** counts every beat equally, so hours-long recordings dominate it. **File mean** counts
every recording equally. A failed analysis scores as every beat missed. Structural defects
(overlaps, sequence breaks, peak/state swaps, coverage) need no labels and should stay at none.

**Heart rate** is compared in 10-second windows as 60 over the median S1-S1 interval, so it measures the
BPM a user reads rather than each label. The last table counts recordings with an S1 F1 below 80% and how
many of them the plausibility gate warned about.

**BPM curve** ([curve.py](curve.py)) compares the curve the app draws with the one it would draw if every beat were
labelled right. Both get the same smoothing, so only wrong beats make a difference. Calling S2 an S1 for a while
costs almost nothing as long as the rhythm holds.

- *Median file* and *file mean* are average errors in BPM per recording; one short, bad recording can move the mean a lot.
  *All time* weighs every second equally, so long recordings dominate it.
- *Within 5* is the share of all time that is within 5 BPM. *Max off* is the share of recordings whose highest BPM is
  wrong by more than 10.
- The second table scores only the solid part of the curve, leaving out what the app dashes as uncertain. Compare it
  together with *shown*: hiding more always makes it easier to be right.
- `curve.deviations` in the output file lists every stretch that is off by more than 5 BPM, worst first: when, how
  far, whether the BPM was doubled or halved, and how much of it the app had marked uncertain.
- It cannot see mistakes that keep the rate, so read it beside F1, not instead of it. Labels shorter than a few seconds
  give no curve and are left out.

**S1/S2 swaps** are 10-second windows in which at least half the beats carry the opposite label.

## EPHNOGRAM and its ECG reference

[ephnogram.py](ephnogram.py) marks an S1 40 ms after each R wave, without looking at the sound. S2 comes
much later, so a swap cannot be mistaken for a timing error. Each recording's ECG is scored only where two
different R-wave detectors agree on every beat and the rhythm is steady for at least 10 seconds. An S1 that would
come after the recording stops is not counted.

- About 25 hours from 21 people are scored: 32 recordings on each side of the split.
- [ephnogram_split.json](ephnogram_split.json) divides people, not recordings. It balances minutes of each
  activity and was not chosen by score.
- **Use the final test only to confirm a finished change.** Tuning on it makes it worthless. To compare training
  recipes, use the out-of-fold scores printed by `training.train_frame_model`, which never score a person the
  network was trained on.
- Left out: 0001 and 0002, which are exact copies of 0031 and 0069 under other subject IDs, and 0019, 0028
  and 0063, whose heart sound the authors call noise or disconnected.
- Movement that spoils the ECG usually spoils the sound too, so the scores lean towards easier stretches.
- There is no S2 reference, and ectopic beats are left out.

## SensSmartTech

[senssmarttech.py](senssmarttech.py) reads 338 half-minute recordings of 32 people, made with a chest sensor at the
apex. The reference comes from the ECG as for EPHNOGRAM, using whichever of the four leads shows the most beats.

- S1 is marked 70 ms after each R wave, because the sound comes later here than in EPHNOGRAM. That was measured on the
  development people with this engine, so trust the 60 ms scores less than the 100 ms ones.
- The 16 development people were picked at random, before anything was scored. The final-test rule above applies here too.
- Three recordings without 10 steady seconds of ECG are left out.

## PhysioNet 2016

The six training sets come from different hospitals and devices, so they are split whole: the models train on
B, D and E, and A, C and F (527 recordings) are the test. Labels are the hand-corrected S1 and S2 states, without
noisy stretches.

- Read the per-set table. Set F is by far the hardest; its scores move by a point or two between training runs.
- The labels began as the output of Springer's segmenter, which favours that method in comparisons.
- Set A shares patients with the 792 recordings of Springer's `example_data.mat`, so never train on it.
- The training mix was chosen after looking at these sets, so their scores are slightly optimistic. The decoder's
  settings were not: they were tuned on cross-validated training recordings.

## PASCAL's swapped clips

About a dozen of the 105 clips come out with S1 and S2 the wrong way round. Nearly all have a heart rate of 110 BPM or
more, where systole and diastole last about equally long, so timing does not show which sound is S1.

- Some of these labels may be reversed. The labelled S1 is the higher-pitched sound in 12 of the 14 clips, against
  about 1 in 10 of the others, although the network uses pitch too, so its errors would look like this either way.
  In three clips (`141_..._C`, `153_..._B`, `154_..._B`) the labelled systole also varies about twice as much from
  beat to beat as diastole, which is unusual. The rest cannot be settled from timing.
- Swaps in CirCor look the same: 28 of 29 out-of-source swaps were at 109 BPM or more.
- A rule that swaps labels back, using the expected systole, its steadiness and the network's own evidence, was
  cross-validated on training recordings. It broke more correct recordings than it fixed, so there is none.
- A fast heart alone is not the problem. SensSmartTech, whose reference is an ECG, has no swapped windows at any heart
  rate. It covers only healthy adults at one chest position.

## Comparison with published methods

Jang et al. 2024: the 792 recordings of Springer's `example_data.mat`, S1 and S2 within 60 ms, averaged per recording,
recordings over 10.2 s only. All but the engine were trained on these recordings with 10-fold cross-validation by patient.

| Method | F1 |
|---|---:|
| Jang 2024, as published | 97.6 |
| Jang 2024, rebuilt here | 97.3 |
| U-Net on this project's spectrogram plus envelopes | 97.2 |
| Renna 2019 U-Net, rebuilt here | 96.8 |
| The earlier dilated FrameNet | 96.1 |
| This engine, never trained on these recordings | 95.8 |

TFAN (2020): the start of all four states within 100 ms. The paper trained on 50 set A recordings.

| PhysioNet set | TFAN, as published | This engine |
|---|---:|---:|
| A | 97.2 | 99.0 |
| C | 94.2 | 94.8 |
| F | 92.6 | 81.0 |

- The engine trains on sets B, D and E, so they are left out.
- Sounds were widened to the labels' usual length before scoring, because the engine marks them narrower.
- Neither paper has public code. The TFAN rebuild scored far below the paper (73.7 on set F), so its figures are unconfirmed.
- Jang chose each model on the fold it was tested on, and which recordings it scored had to be inferred.

## Manual label quality

- Only S1 was checked by hand. **Manual S2 timings are inaccurate**, so S2 scores for manual cohorts
  are written to the JSON but not printed. Use CirCor for S2.
- Annotations start as a copy of an algorithm's output, which can favour similar algorithms.
- A folder containing a file named `do not benchmark...` is left out of the scores.

## The held-out split

[manual_split.json](manual_split.json) lists recordings by audio fingerprint, so renaming or adding
files cannot move a training recording into the test set. New annotated recordings count as held out
and are not trained on until you assign them, which keeps each source on one side:

```powershell
python -m benchmarking.split               # show what is unlisted
python -m benchmarking.split --assign-new  # assign it, then retrain
```

## Data locations

| Data | Default | Override |
|---|---|---|
| Annotated recordings | `inputs/`, else `../bpm_analysis/inputs` | `PCG_MANUAL_INPUTS` |
| Public datasets | `../cardiology-research-library/Datasets/PCG` | `PCG_DATASETS` |

The dataset folder holds `circor-digiscope-1.0.3/training_data`, `physionet-challenge-2016`, `pascal-chs-2011`,
`physionet-ephnogram` and `senssmarttech`.
