# Benchmarking

Run the full benchmark suite across:
- **Manual corpus** (107 annotated recordings, plus the deterministic 25% held-out subset)
- **CirCor unseen subjects** (862 recordings disjoint from training subjects, S1 and S2)
- **PASCAL A+B** (105 unseen recordings, S1)
- **Structural Defects** (overlap, sequence, peak/state swap, coverage)

```powershell
python -m benchmarking.run_benchmark --detector learned --jobs 10
python -m benchmarking.run_benchmark --detector heuristic --jobs 10
```

Set `PCG_DATASETS` to override the public PCG dataset root and `PCG_MANUAL_INPUTS`
to override the annotated manual recordings directory.
