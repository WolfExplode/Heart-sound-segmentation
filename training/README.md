# Training Pipeline

All three production models are trained cleanly from canonical `.annotation.json`
files and the CirCor training split (subject-disjoint from the 862 unseen test
recordings), sharing the exact pure-NumPy signal conditioning and named feature
extractors used at inference.

## Steps

```powershell
# 1. Train FrameNet (4-fold source/subject-grouped OOF + final model on GPU)
python -m training.train_frame_model

# 2. Train unified S1 HistGB scorer (with feature_names schema)
python -m training.train_s1_scorer

# 3. Train cycle-conditioned S2 delay regressor (with feature_names schema)
python -m training.train_s2_regressor
```

Each exported `.npz` in `pcg/engine/models/` embeds `schema_version` and
`feature_names` (or `frame_rate` + `band_hz`) and is verified numerically against
PyTorch/scikit-learn before saving.

## Data

The manual recordings used are the `train` list in
[manual_split.json](../benchmarking/manual_split.json); see
[the held-out split](../benchmarking/README.md#the-held-out-split) before adding recordings.
Preprocessed signals are cached in `outputs/train_cache/`. An entry is rebuilt when its audio, its
labels, or the preprocessing changes.

Run the three steps in order: the second and third use out-of-fold predictions from the first.
Afterwards, run the benchmark against a saved baseline before keeping the new models.
