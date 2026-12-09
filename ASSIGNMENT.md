# One-day assignment: What does this culture do with a stimulus?

**Device:** CL1-2544-093 · **Data:** Dec 6 recordings e1, hv1, hv2, cf (about 2 GB, in fdata/) · **Time:** one day
**Hand in:** a reusable Python package with tests, a 4-page report, a 15-minute defense of your results

## Data

Each trial is 65 ms on all 64 electrodes at 25 kHz (pulse at sample 125). Files are 16-bit integers, 0.195 µV per count, ordered trial → sample → electrode; fdata/index.json lists them. See README.md and load_cl1.py.

- **e1:** 59 electrodes pulsed × 4 pulse types (negative-first / positive-first × 0.5 / 2.5 uA), 20 trials each, 40 no-pulse trials.
- **hv1, hv2:** the same electrodes at 3–6 and 7–9 uA, about 10 trials per condition.
- **cf:** electrode 51 at 8 and 3 uA, electrodes 20, 36, 50 at 8 uA (100 trials each), electrode 59 at 2.5 uA (30 trials), 40 no-pulse trials.

**Leads from a rough screen (unverified):** at 2.5 uA almost every apparent response is on electrode 34, whichever electrode is pulsed; 51 at 8 uA appears to drive 29 and 44; electrode 59 lights up half the array in cf but nothing in e1.

## Part 1 — Recover the first 5 ms

The current pipeline discards the period right after the pulse, which is where directly activated neurons fire. Artifact scales with current and flips with polarity; neurons do neither. Use the four pulse types to build an artifact model per electrode that exploits this, and compare it with median subtraction and the weak-pulse method. **Prove it:** inject synthetic spikes of known size and time into real trials and report detection rate against false-alarm rate at 1, 2, 3 and 5 ms after the pulse. State the earliest time you can trust, per electrode.

## Part 2 — Direct or synaptic?

Sort spikes into units on the responding electrodes. For every evoked response, measure latency and trial-to-trial jitter, and classify it as direct activation or synaptically relayed. Settle electrode 34: neuron, artifact, or amplifier recovery? Show whether median subtraction is removing time-locked responses that exist in every trial.

## Part 3 — Dose-response with 10 trials per condition

Fit response probability against current (0.5 to 9 uA) for every pulsed/listening pair, in one hierarchical model that shares information across pairs so that 10-trial conditions are usable. Report a threshold current with a credible interval per pair, control false discoveries across all pairs, and compare negative-first with positive-first. Then compute how many trials the next experiment needs to detect a 20-point change in response probability.

## Part 4 — State and stability

Does activity in the 5 ms before a pulse predict whether the culture responds on that trial? Does the 51 → 29/44 response change over the 100 trials (fatigue, potentiation)? Use both to explain the electrode 59 discrepancy, or rule them out and show what does.

## Part 5 — How much does the culture know?

Train a decoder that takes one trial of neural activity and predicts which electrode was pulsed and at what current. The hard part is the control: **prove the decoder is reading neurons and not leftover artifact.** Design that proof yourself and defend it. Report the information in bits, and how it depends on the time window used.

## Rules

- Every claim sits next to its no-pulse and control-electrode comparison.
- Fix every analysis setting before looking at results; list them.
- A well-evidenced "nothing here" beats an unsupported finding.
- Parts 1–3 are required. Parts 4–5 are where you show how far you can go.
