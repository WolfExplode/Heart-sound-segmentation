# Training Pipeline

FrameNet, the engine's only model, is trained from canonical `.annotation.json`
files, the EPHNOGRAM development people, PhysioNet 2016 sets B, D and E, and the CirCor training split (patient-disjoint from the unseen test
recordings), with the same signal conditioning the engine uses.

## Run

```powershell
python -m training.train_frame_model
```

This cross-validates the recipe in four folds that never split a person (scores are in
`outputs/train_cache/frame_report.json`), then trains on everything and writes
`pcg/engine/models/frame_model.npz`. The NumPy inference is checked against PyTorch before saving.

## FrameNet

FrameNet is a 1-D U-Net after [Renna et al. 2019](https://doi.org/10.1109/JBHI.2019.2894222) and Jang et al. 2024:
it reads the spectrogram at five time scales and scores S1, systole, S2 and diastole. It replaced a dilated
network that scored lower on unseen hospitals and unseen children with the same training data. The papers' envelope inputs
added little on top of the spectrogram, so they are not used.

The model is two networks with averaged probabilities. The second is trained with S1 and S2 made louder or quieter at
random, and with added background noise. Trained with each source left out in turn, it scored better than the plain
recipe on unfamiliar children, home recordings and exercise, but worse on PhysioNet set B. The average beat the plain
recipe on all five sources tried. Varying the heart rate, averaging weights over time, and sampling recordings more
evenly did not help enough to keep.

Four-fold scores barely show such differences, because every fold still holds recordings from each source. Leave whole
sources out when judging a change meant for new devices.

Earlier versions put decision trees and hand-weighted scores between FrameNet and the beats. The decoder in
`pcg/engine/cycle_path.py` replaced them all and scores the same or better on unseen recordings.

Judge fast hearts by the out-of-fold EPHNOGRAM scores, not the benchmark's development row: the older network fitted
one training recording (ECGPCG0037) much better, yet was no better on people it had not seen.

## Data

Four sources are used. FrameNet draws 25% of its crops from the manual recordings, 20% from CirCor, 25% from
the EPHNOGRAM development people (rest, cycling, walking and treadmill) and 30% from PhysioNet 2016 (mostly adult
clinical recordings, at most 600 per set). PhysioNet sets A, C and F are never used, because they are the test.

EPHNOGRAM has no sound labels, so `benchmarking/ephnogram.py` makes them: the ECG gives each beat, and the
median envelope of about 30 surrounding beats shows how long after it S1 and S2 come. Footsteps are not in step
with the heart and drop out.

The manual recordings used are the `train` list in
[manual_split.json](../benchmarking/manual_split.json); see
[the held-out split](../benchmarking/README.md#the-held-out-split) before adding recordings.
Preprocessed signals are cached in `outputs/train_cache/`. An entry is rebuilt when its audio, its
labels, or the preprocessing changes.

Choose between recipes, or decoder settings, by the cross-validated scores, not by the benchmark's test sets.
Then run the benchmark against the saved baseline before keeping a new model.
