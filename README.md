# CL1-2544-093 stimulation data, Dec 6

Contents
  ASSIGNMENT.md    the task
  README.md        this file
  load_cl1.py      Python loader (needs numpy)
  fdata/index.json description of every recording and file
  fdata/e1, cf, hv1, hv2   the recordings (659 .bin files, about 2 GB unzipped)

File format
  Each .bin file holds all trials for one "arm": one pulsed electrode with one
  pulse type. Raw little-endian signed 16-bit integers, no header.
  Order: trial, then sample, then electrode.
      value[trial, sample, electrode] = data[trial*T*64 + sample*64 + electrode]
  Multiply by 0.195 to get microvolts.
  64 electrodes, numbered 0-63. Sampling rate 25000 Hz (fs).
  T = 1625 samples per trial (65 ms). The pulse is at sample 125 (pre), so each
  trial has 5 ms before the pulse and 60 ms after.

index.json
  recordings[i].id      e1, cf, hv2, hv1
  recordings[i].cfg     list of pulse types; position in the list is the cfg number
  recordings[i].arms    key "E_G" = pulsed electrode E with pulse type number G,
                        e.g. "59_0". Key "sham" = trials with no pulse.
                        Each arm gives its file and n, the number of trials.
  recordings[i].active  electrodes flagged as active
  recordings[i].weak    (e1 only) for a strong pulse type, the matching weak
                        pulse type (g) and the current ratio between them
  Electrodes 0, 4, 7, 56 and 63 were never pulsed.

Quick start
  import load_cl1 as cl
  x = cl.load_arm("e1", electrode=59, cfg=0)   # shape (20, 1625, 64), microvolts
  sham = cl.load_arm("e1", sham=True)          # no-pulse trials
  t_ms = cl.time_ms("e1")                      # 0 = pulse
  print(cl.list_arms("cf"))

Check on arrival
  python load_cl1.py     verifies every file is present with the expected size

## Package API

```python
import cl1_explore as cle

recording = cle.CL1Recording("e1", data_root="fdata")
trials = recording.load_arm(electrode=59, cfg=0)
sham = recording.load_arm(sham=True)
time_ms = recording.time_ms()
```

Use `microvolts=False` to read raw integer counts. Run the unit tests with
`python -m pytest` in the project environment.

## Wave_clus sorting

Initialize both source checkouts with `git submodule update --init` and install the pinned Python dependencies with `uv sync`. On Apple Silicon, the bundled Wave_clus uses a native build of Domany and colleagues’ SPC. The first sorting run compiles it to `build/waveclus/cluster_maca64` with Apple’s Command Line Tools. The sorter finds MATLAB on `PATH` or in `/Applications` and runs it locally.

On Linux x86-64, the bundled Wave_clus can use its upstream SPC executable with `matlab` on `PATH`. The optional `docker_image=True` runs the compiled sorter in the pinned SpikeInterface image with MATLAB Runtime.

```python
import cl1_explore as cle

recording = cle.CL1Recording("e1")
cle.Sorter(recording, subset=["sham"], n_workers=2).sort()
events = recording.sorting_results["sham"][34]
recording.save("e1-sorting.snapshot")
restored = cle.CL1Recording.load("e1-sorting.snapshot")
```

Pass `subset=[0, "sham"]` for cfg 0 and sham, or leave it unspecified for every available condition. By default, Wave_clus fits once per listening electrode using snippets from all selected conditions, including raw sham when selected. Pass `group_by="condition"` to fit each cfg or sham separately. Results remain indexed by cfg or sham and listening electrode. Match `events.attrs["unit_scope"]` across tables before comparing unit IDs. Each row retains the cfg, stimulating electrode, stored trial, peak sample, and time within the clip. A missing unit ID means the candidate was left unassigned or there were too few snippets for Wave_clus. Adjustable detection settings include `threshold_multiplier`, `polarity`, and `event_window_ms`. Additional keywords such as `min_clus` go to the SpikeInterface wrapper.

## Artifact removal

```python
rec = cle.CL1Recording("e1")
remover = cle.ArtifactRemover(rec, mode="median", n_jobs=4)
remover.apply(subset=[0])
clean = rec.load_arm(59, cfg=0, artifact_removal="median")
rec.plot_trial(0, 34, stim_electrode=59, cfg=0, artifact_removal="median")
rec.plot_spikes(None, 34, stim_electrode=59, cfg=0, artifact_removal="median")

cle.Sorter(rec, subset=[0], artifact_removal=remover, n_workers=3).sort()
rec.plot_sorted_spikes(34, cfg=0, artifact_removal="median")
events = rec.corrected_sorting_results["median"][0][34]
```

Spike detection defaults to 300–6,000 Hz in `Sorter`, `ArtifactRemover.cross_validate()`, `ArtifactRemover.synthetic_waveform()`, `calc_summary()`, and `plot_spikes()`. Pass `bandpass_hz=(low, high)` to change the band or `bandpass_hz=None` for broadband analysis. The filter runs on trial traces after correction and before peak detection, with the threshold calibrated on band-passed sham baseline voltage when sham is available. It treats each finite run separately and preserves blanked samples. Corrected arms are saved as broadband voltage and can be reused with either detector. Part 1 uses the same detector to select sham and fallback template peaks. It extracts the templates in original voltage units for injection before correction. The notebook keeps broadband and filtered benchmark caches separate.

When a corrected fit includes sham, its shared sham labels are also available at `rec.corrected_sorting_results[mode]["sham"][electrode]`. Use `plot_sorted_spikes(sham=True, artifact_removal=mode)` to plot those labels on raw sham waveforms.

- `median` subtracts the baseline-centered median template from each stimulated arm. `weak_pulse` subtracts a scaled median template from the paired weak arm, using the export’s current ratio. Only configured strong arms get corrected.
- `four_pulse` fits sample-wise voltage against signed current using the four condition means for each stimulating and listening electrode pair. Each eligible electrode needs two matched amplitudes with both polarities.
- `polynomial` calls SpikeLab per trial at the recorded pulse time. Options include `artifact_window_ms` and `poly_order`. Blanked samples are stored as `NaN`, and Wave_clus receives only snippets with all samples available.
- `eraasr` is a [single-pulse adaptation of ERAASR](https://pmc.ncbi.nlm.nih.gov/articles/PMC5833982/). It fits sequential channel and trial components per stimulating electrode and cfg, using the other repeats to correct each target repeat. The channel stage excludes the target, stimulating electrode, flat sham channels, and optional neighbors supplied through `eraasr_channel_exclusions`, a mapping from target channel to reference channels to omit. Supply exclusions only when your channel map is verified. The default ranks are `eraasr_channel_rank=4` and `eraasr_trial_rank=2`. Set the trial rank to zero for the channel-only comparison. `eraasr_window_ms=(0, 60)` is the default correction window, clipped to the available post-pulse samples with a 1 ms taper at the end. The recording saves the window, ranks, and channel exclusions in `rec.artifact_parameters["eraasr"]`. Samples with unusable voltage are stored as `NaN` within that window.

Sham always uses raw voltage. All methods preserve the pre-pulse samples. Template methods subtract from pulse onset through the end of the clip. `subset` is optional and limits the configurations held in memory. Use `overwrite=True` to refit a saved correction. Snapshots include corrected arrays and separate corrected sorting results. Pass a mode string to `Sorter` to use corrections you already computed, or pass the `ArtifactRemover` instance to fill missing arms for the selected configurations.

### Synthetic spike recovery

```python
remover = cle.ArtifactRemover(rec, mode="median", n_jobs=4)
waveform_uv = remover.synthetic_waveform(59, cfg=2, listening_electrode=34)
prefix, results = remover.cross_validate(
    subset=[2], stim_electrodes=[59], listening_electrodes=[34],
    multiplier=4, amplitude_uv=30,
)
rec.save("e1-validation.pkl")
```

Templates are 4×-noise median waveforms from sham by default, with a fallback to SpikeLab-corrected snippets beyond the first 5 ms in the same arm. A fallback template excludes the held-out repeat. Detection noise is calibrated from sham so it stays fixed across held-out trials and methods. `amplitude_uv` fixes the absolute peak magnitude for comparisons. Omit it to use the measured template amplitude.

Each held-out clip is tested independently at 1, 2, 3, 4, and 5 ms by default. A position is skipped when the corrected control contains a peak within ±0.2 ms of it. The three template methods subtract an in-fold fit and SpikeLab refits each injected trial. Results include the control peaks, occupied positions, attempted positions, matched detections, and detection rate. Control crossings may include native spikes. Treat them as background crossings when estimating false alarms. Missing templates or zero attempts give a missing recovery rate. Settings and the result columns are preserved in `rec.summary` when saving a snapshot.

ERAASR evaluates isolated injections through the fixed components for each held-out repeat. Channel-only results are stored under a separate `cv_eraasr_channel_only_…` prefix. For example, run both stages and the ablation on a pilot arm before comparing the five artifact methods on the strong configurations in `experiments/exploration.ipynb`.

```python
for rank in (2, 0):
    remover = cle.ArtifactRemover(rec, mode="eraasr", eraasr_trial_rank=rank)
    prefix, rows = remover.cross_validate(
        subset=[0, 2], stim_electrodes=[59], listening_electrodes=[34, 18],
        multiplier=4, amplitude_uv=30,
    )
    print(prefix, rows["synthetic_detection_rate"].mean())
```

Snapshots use gzip by default. You can choose `compression="bz2"`, `"xz"`, or `"none"`. Use `include_cache=True` to save raw arms already loaded in memory, and `CL1Recording.load(path, data_root=...)` if you move the export. Load snapshots you trust because they use Python pickle.

### Analyze saved sorted spikes

The Part 2 analysis reads an existing electrode-pooled sort. Each method must have its own pooled sham labels. Start with one electrode for waveform review and run the recording-wide response test once for inference.

```python
import cl1_explore as cle

rec = cle.CL1Recording.load("fdata/processed/spike-sorting/e1-median-eraasr-sorted.pkl")
median = cle.SortingAnalysis(rec, artifact_removal="median")
channels, units = median.quality(electrodes=[34])
cfg = rec.find_config(2.5, "negative-first")
median.plot_raster(59, cfg, 34)
median.plot_overview()
responses = median.evoked_responses()
median.plot_latency(responses, 59, cfg)
trial_outcomes = median.trial_responses(59, cfg, 34)
```

The histogram counts each trial once per bin. The overview averages stimulated arms equally and shows sham separately. Response tests compare each unit’s trial occupancy against the same unit in sham across fixed 1–5, 5–10, 10–20, 20–40, and 40–60 ms windows, truncated to sortable samples. Tests use one-sided Fisher exact probabilities and Benjamini–Hochberg correction within each recording and method. ERAASR is the primary analysis. Restricting the electrodes makes the output descriptive. A window with incomplete snippet exposure is excluded for that trial in both numerator and denominator. Read mean first-spike latency and sample SD alongside the hit counts and raster.

For a paired review after both methods finish:

```python
eraasr = cle.SortingAnalysis(rec, artifact_removal="eraasr")
counts, repeats = median.compare_methods(
    eraasr, electrodes=[34], arms=[(59, cfg)], include_trials=True
)
early = repeats.query("start_ms == 1 and second_hit and not first_hit")
if not early.empty:
    median.plot_waveform_review(59, cfg, 34, other=eraasr, trials=early.trial)
```

An ERAASR-only event can reflect a residual artifact or a clustering difference. Inspect the raw repeats, subtracted template, residuals, control electrodes, and sham unit waveforms before marking a response as waveform-plausible. Pass reviewed keys as `{(stim, cfg, electrode, unit_id, start_ms): True}` to `evoked_responses(reviewed=...)` to apply the timing criteria. Timing classes are operational. Shared sham trials and short clips limit inference. The detector's 0.5 ms peak separation also limits how refractory-period statistics can be interpreted.

### Part 3 dose–response and polarity

From the project root, run `uv run python -m cl1_explore.models --sensitivity`. The workflow reads completed ERAASR sorts, writes trial and binomial tables to `fdata/processed/part3`, and reuses saved posterior draws when input counts match. Use `--prepare-only` to extract labels while sorting is in progress. The four-block dose fit requires all four ERAASR checkpoints. The separate polarity fit requires only e1. Use `--output PATH` for an independent output directory.

The primary event is any assigned spike in [5, 20) ms. Each usable trial contributes once per listening channel. Sham uses the same rule with no stimulator or current. Trial tables retain missing outcomes, counts, and first spike times. One physical trial is shared across listening channels, and spontaneous activity also contributes to observed responses. The likelihood treats the aggregated counts as binomial conditional on the model. Residual shared activity may make posterior intervals too narrow.

Thresholds use the e1 reference block. In threshold columns, `-inf` means already at or above 50% at 0.5 µA; `inf` means 50% was never reached through 9 µA. Blank thresholds indicate no usable data for the pair. The discovery table uses a separate criterion of 10 percentage points above same-channel hv2 sham at 8 µA. Compare `diagnostics_passed`, the fitted-versus-observed calibration plot, and the sensitivity fits before reporting estimates. Shared block shifts and a common current slope are assumptions, especially across blocks with little dose overlap.

```python
import xarray as xr
from cl1_explore.models import DoseReport, trials_for_change

print(trials_for_change(.50, change=.20, usable_fraction=.90))
with xr.open_datatree("fdata/processed/part3/dose-all-5-20ms.nc", engine="h5netcdf") as fit:
    model = DoseReport(fit)
    print(model.trial_plan(51, 29, 8, "hv2", change=.20))
```

The planner assumes equal allocation, independent trials, and one prespecified two-sided comparison at 5% significance and 80% power. It reports feasibility when a 20-point shift would take some posterior draws outside [0, 1]. The example calculation of 93 usable trials per condition applies to 50% versus 70%.
