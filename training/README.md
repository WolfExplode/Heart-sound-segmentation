# Training Pipeline

All three production models are trained cleanly from canonical `.annotation.json`
files and the CirCor training split (subject-disjoint from the 862 unseen test
recordings), sharing the exact pure-NumPy signal conditioning and named feature
extractors used at inference.

## Steps

```powershell
# 1. Train FrameNet (4-fold source/subject-grouped OOF + final model on GPU)
python -m training.train_frame_model

# 2. Train heuristic-free unified S1 HistGB scorer (with feature_names schema)
python -m training.train_s1_scorer

# 3. Train cycle-conditioned S2 delay regressor (with feature_names schema)
python -m training.train_s2_regressor
```

Each exported `.npz` in `pcg/engine/models/` embeds `schema_version` and
`feature_names` (or `frame_rate` + `band_hz`) and is verified numerically against
PyTorch/scikit-learn before saving.
