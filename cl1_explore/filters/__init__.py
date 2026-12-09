"""Filtering for spike detection on trial-aligned voltage traces."""

import numpy as np
from scipy.signal import butter, sosfiltfilt

SPIKE_BAND_HZ = (300.0, 6000.0)


class SpikeBandpass:
    """Zero-phase Butterworth filter applied independently to each trace."""

    def __init__(self, fs: float, bandpass_hz: tuple[float, float] = SPIKE_BAND_HZ):
        low, high = map(float, bandpass_hz)
        if not np.isfinite(fs) or not 0 < low < high < fs / 2:
            raise ValueError("bandpass_hz must satisfy 0 < low < high < Nyquist")
        self.bandpass_hz = (low, high)
        self._sos = butter(4, self.bandpass_hz, btype="bandpass", fs=fs, output="sos")
        self._padlen = 3 * (2 * len(self._sos) + 1)

    def apply(self, voltage: np.ndarray, *, axis: int = -1) -> np.ndarray:
        """Keep gaps masked and filter only finite runs long enough for padding."""
        voltage = np.asarray(voltage)
        dtype = np.result_type(voltage.dtype, np.float32)
        finite = np.isfinite(voltage)
        if voltage.shape[axis] <= self._padlen:
            return np.full(voltage.shape, np.nan, dtype=dtype)
        if finite.all():
            return sosfiltfilt(self._sos, voltage, axis=axis, padlen=self._padlen).astype(dtype)

        traces = np.moveaxis(voltage, axis, -1)
        rows = traces.reshape(-1, traces.shape[-1])
        valid = np.moveaxis(finite, axis, -1).reshape(rows.shape)
        filtered = np.full(rows.shape, np.nan, dtype=dtype)
        complete = valid.all(axis=1)
        if complete.any():
            filtered[complete] = sosfiltfilt(self._sos, rows[complete], padlen=self._padlen)
        for row in np.flatnonzero(~complete & valid.any(axis=1)):
            edges = np.flatnonzero(np.diff(valid[row], prepend=False, append=False))
            for start, stop in edges.reshape(-1, 2):
                if stop - start > self._padlen:
                    filtered[row, start:stop] = sosfiltfilt(
                        self._sos, rows[row, start:stop], padlen=self._padlen
                    )
        return np.moveaxis(filtered.reshape(traces.shape), -1, axis)
