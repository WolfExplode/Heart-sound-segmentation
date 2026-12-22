# Benchmarking

```powershell
python -m benchmarking.run_benchmark --jobs 10 --output outputs/after.json --baseline benchmarking/baseline.json
python -m benchmarking.run_benchmark --detector heuristic                      # zero-ML baseline
python -m benchmarking.run_benchmark --final-test                              # also the EPHNOGRAM test people
```

[baseline.json](baseline.json) holds the results of the bundled models. Replace it when you accept a change.

| Cohort | What it tells you |
|---|---|
| Manual, all | Includes training recordings, so use it only to spot regressions |
| Manual, held out | Recordings the models never saw |
| Manual, held out, unseen source | The same, without uploaders or series that appear in training |
| CirCor, unseen patients | Public clinical recordings of patients not in training, including those listed under two IDs |
| PhysioNet 2016, adults | Mostly adult clinical recordings, never used in training. The only check on adult S2 timing |
| PASCAL A+B | A dataset never used in training; the best check on unfamiliar audio |
| EPHNOGRAM, development | Rest, cycling, walking and treadmill tests, with beats taken from a simultaneous ECG. The models train on these people, so use it only to spot regressions |
| EPHNOGRAM, final test | The same for other people. Scored only with `--final-test` |

**Pooled F1** counts every beat equally, so hours-long recordings dominate it. **File mean** counts
every recording equally. A failed analysis scores as every beat missed. Structural defects
(overlaps, sequence breaks, peak/state swaps, coverage) need no labels and should stay at none.

**Heart rate** is compared in 10-second windows as 60 over the median S1-S1 interval, so it measures the
BPM a user reads rather than each label. The last table counts recordings with an S1 F1 below 80% and how
many of them the plausibility gate warned about.

**S1/S2 swaps** are 10-second windows in which at least half the beats carry the opposite label.

## EPHNOGRAM and its ECG reference

[ephnogram.py](ephnogram.py) marks an S1 40 ms after each R wave, without looking at the sound. S2 comes
much later, so a swap cannot be mistaken for a timing error. Each recording's ECG is scored only where two
different R-wave detectors agree on every beat and the rhythm is steady for at least 10 seconds.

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

## PhysioNet 2016

A fixed random sample of up to 100 recordings from each of the training sets A to F (479 in all), with the
hand-corrected S1 and S2 labels. Noisy stretches are left out.

- The pooled score weights the six sources about equally, so read the per-set table. Set F is by far the hardest.
- The labels began as the output of Springer's segmenter, which favours that method in comparisons.
- The rule that lets a confident FrameNet S2 override the delay regressor was chosen on this sample. On 860
  other recordings from the same sets it raised S2 F1 within 60 ms from 84.2% to 93.1%.

## Manual label quality

- Only S1 was checked by hand. **Manual S2 timings are inaccurate**, so S2 scores for manual cohorts
  are written to the JSON but not printed. Use CirCor for S2.
- One held-out recording, 2.9 hours long, dominates the pooled manual scores. Only 9 of its 25,327 S1 labels were
  set by hand, so a lower score there can mean the detector stopped repeating an older one's guesses in noise.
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

The dataset folder holds `circor-digiscope-1.0.3/training_data`, `physionet-challenge-2016`, `pascal-chs-2011` and `physionet-ephnogram`.
