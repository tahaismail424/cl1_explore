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
