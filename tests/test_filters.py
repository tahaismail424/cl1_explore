import numpy as np

from cl1_explore.filters import SpikeBandpass


def test_spike_bandpass_preserves_spike_band_and_keeps_gaps_local():
    fs = 25000
    t = np.arange(2500) / fs
    low = np.sin(2 * np.pi * 60 * t)
    pulse = np.cos(2 * np.pi * 1000 * (t - t[1250]))
    high = np.sin(2 * np.pi * 9000 * t)
    mixed = low + pulse + high
    bandpass = SpikeBandpass(fs)
    filtered = bandpass.apply(mixed)
    np.testing.assert_allclose(filtered[300:-300], pulse[300:-300], atol=0.03)
    assert np.argmax(filtered[1245:1255]) + 1245 == 1250

    split = mixed.copy()
    split[1000:1100] = np.nan
    split[1110:1120] = np.nan  # Isolate a finite run shorter than the filter padding.
    multi = bandpass.apply(np.column_stack([mixed, split]), axis=0)
    np.testing.assert_allclose(multi[:, 0], filtered)
    np.testing.assert_allclose(multi[:1000, 1], bandpass.apply(split[:1000]))
    assert np.isnan(multi[1000:1120, 1]).all()
    np.testing.assert_allclose(multi[1120:, 1], bandpass.apply(split[1120:]))
