# Training Pipeline

All three production models are trained cleanly from canonical `.annotation.json`
files, the EPHNOGRAM development people, PhysioNet 2016 sets B, D and E, and the CirCor training split (patient-disjoint from the unseen test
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

## FrameNet

FrameNet is a 1-D U-Net after [Renna et al. 2019](https://doi.org/10.1109/JBHI.2019.2894222) and Jang et al. 2024:
it reads the spectrogram at five time scales and scores S1, systole, S2 and diastole. It replaced a dilated
network that scored lower on unseen hospitals and unseen children with the same training data. The papers' envelope inputs
added little on top of the spectrogram, so they are not used.

Judge fast hearts by the out-of-fold EPHNOGRAM scores, not the benchmark's development row: the older network fitted
one training recording (ECGPCG0037) much better, yet was no better on people it had not seen.

## Data

Four sources are used. FrameNet draws 25% of its crops from the manual recordings, 20% from CirCor, 25% from
the EPHNOGRAM development people (rest, cycling, walking and treadmill) and 30% from PhysioNet 2016 (mostly adult
clinical recordings, at most 600 per set). PhysioNet sets A, C and F are never used, because they are the test.

EPHNOGRAM has no sound labels, so `benchmarking/ephnogram.py` makes them: the ECG gives each beat, and the
median envelope of about 30 surrounding beats shows how long after it S1 and S2 come. Footsteps are not in step
with the heart and drop out. The S2 regressor does not use them, because they are averages over many beats.

The manual recordings used are the `train` list in
[manual_split.json](../benchmarking/manual_split.json); see
[the held-out split](../benchmarking/README.md#the-held-out-split) before adding recordings.
Preprocessed signals are cached in `outputs/train_cache/`. An entry is rebuilt when its audio, its
labels, or the preprocessing changes.

Run the three steps in order: the second and third use out-of-fold predictions from the first.
Afterwards, run the benchmark against a saved baseline before keeping the new models.
