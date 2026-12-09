# CL1 take-home assignment

- The task and required deliverables are in [ASSIGNMENT.md](ASSIGNMENT.md). Parts 1–3 are required.
- The flat Python package is `cl1_explore`. Use `import cl1_explore as cle` and run tests with `python -m pytest` in the project environment.
- The supplied export lives in `fdata/`. Construct `cle.CL1Recording("e1", data_root="fdata")` for one block. The class reads metadata and loads voltage on demand by arm. The original `load_cl1.py` now delegates to the package.
- One arm is one stimulating electrode and pulse configuration, or sham (no pulse). One trial has 1,625 samples by 64 listening channels. Sample 125 is pulse time, at 25 kHz. Stored repeat indices locate clips in the file. Their chronological order is unconfirmed.
- Use the per-arm counts in the index. They total 4,760 clips for `e1`, including 40 sham clips. The separate `e1` summary field says 4,960.
- Part 1 focuses on `e1`. Compare median subtraction, weak-pulse subtraction, and a model using the four current and polarity combinations. Evaluate on the same held-out stimulated trials with synthetic injections at 1, 2, 3, and 5 ms. Keep sham as a no-pulse comparison. Mena et al. and SpikeLab were discussed as published or packaged benchmarks. No benchmark has been implemented or validated yet.
- Future I/O can add bulk loading, selection by repeat, stimulating electrode, current and polarity, and pandas summaries by stimulation condition and listening channel. The current API loads one arm at a time.
