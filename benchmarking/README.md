# Benchmarking

```powershell
python -m benchmarking.run_benchmark --jobs 10 --output outputs/after.json --baseline benchmarking/baseline.json
python -m benchmarking.run_benchmark --detector heuristic                      # zero-ML baseline
```

[baseline.json](baseline.json) holds the results of the bundled models. Replace it when you accept a change.

| Cohort | What it tells you |
|---|---|
| Manual, all | Includes training recordings, so use it only to spot regressions |
| Manual, held out | Recordings the models never saw |
| Manual, held out, unseen source | The same, without uploaders or series that appear in training |
| CirCor, unseen subjects | Public clinical recordings disjoint from the training subjects |
| PASCAL A+B | A dataset never used in training; the best check on unfamiliar audio |

**Pooled F1** counts every beat equally, so hours-long recordings dominate it. **File mean** counts
every recording equally. A failed analysis scores as every beat missed. Structural defects
(overlaps, sequence breaks, peak/state swaps, coverage) need no labels and should stay at none.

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

The dataset folder holds `circor-digiscope-1.0.3/training_data` and `pascal-chs-2011`.
