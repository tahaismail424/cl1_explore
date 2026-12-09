"""Single-pulse ERAASR, based on O'Shea and Shenoy (doi:10.1088/1741-2552/aaa365)."""

import warnings
from dataclasses import dataclass

import numpy as np


def _channel_weights(training, gram, total, target, references, valid, rank):
    """Fit a baseline-anchored regression on reference-channel PCA scores."""
    ref_gram = gram[np.ix_(references, references)]
    ref_total = total[references]
    covariance = ref_gram - np.outer(ref_total, ref_total) / len(training)
    eigenvalues, vectors = np.linalg.eigh(covariance)
    cutoff = max(covariance.shape) * np.finfo(covariance.dtype).eps * eigenvalues[-1]
    k = min(rank, np.count_nonzero(eigenvalues > max(0, cutoff)), np.count_nonzero(valid))
    if not k:
        return None
    basis = vectors[:, -k:]
    if valid.all():
        scores_gram = basis.T @ ref_gram @ basis
        response = basis.T @ gram[references, target]
        coefficients = np.linalg.lstsq(scores_gram, response, rcond=None)[0]
    else:
        scores = training[np.ix_(valid, references)] @ basis
        coefficients = np.linalg.lstsq(scores, training[valid, target], rcond=None)[0]
    return basis @ coefficients


def _trial_basis(residuals, rank, input_scale):
    """Fit temporal components from usable training repeats for one channel."""
    training = residuals[np.isfinite(residuals).all(axis=1)].T
    if not training.size:
        return np.empty((residuals.shape[1], 0))
    centered = training - training.mean(axis=0)
    vectors, singular, _ = np.linalg.svd(centered, full_matrices=False)
    cutoff = max(centered.shape) * np.finfo(centered.dtype).eps * max(singular[0], input_scale, 1)
    return vectors[:, : min(rank, np.count_nonzero(singular > cutoff))]


@dataclass
class _TrialProjection:
    basis: np.ndarray
    valid: np.ndarray

    def predict(self, signal):
        values = signal[self.valid]
        if self.valid.all():
            coefficients = self.basis.T @ values
        else:
            coefficients = np.linalg.lstsq(self.basis[self.valid], values, rcond=None)[0]
        return self.basis @ coefficients


@dataclass
class ERAASRResult:
    traces: np.ndarray
    start: int
    taper: np.ndarray
    projections: dict[tuple[int, int], _TrialProjection]

    def injected(self, control, trials, channels, eligible, window, additions):
        """Apply isolated, single-channel injections through the frozen fold operators."""
        test = control[trials].copy()
        test[:, window] += additions
        stop = self.start + len(self.taper)
        overlap_start = max(self.start, window.start)
        overlap_stop = min(stop, window.stop)
        if overlap_start >= overlap_stop:
            return test

        input_slice = slice(overlap_start - window.start, overlap_stop - window.start)
        fit_slice = slice(overlap_start - self.start, overlap_stop - self.start)
        signal = np.zeros(len(self.taper))
        for row, channel in np.argwhere(eligible):
            projection = self.projections.get((trials[row], channels[channel]))
            if projection is not None:
                # The channel fit excludes the target, so only the trial stage sees its injection.
                signal[fit_slice] = additions[row, input_slice, channel]
                test[row, self.start:stop, channel] -= self.taper * projection.predict(signal)
        return test


def clean_arm(raw, *, pre, fs, stim_electrode, channel_rank, trial_rank, window_ms, exclusions,
              usable_channels, targets=None, keep_projections=False, arm_key=None):
    """Fit and apply both stages independently to each held-out repeat of one arm."""
    if len(raw) < 3:
        raise ValueError("ERAASR needs at least three repeats in each arm")
    if pre < 1:
        raise ValueError("ERAASR needs pre-pulse samples for baseline centering")
    start = pre + round(window_ms[0] * fs / 1000)
    stop = min(raw.shape[1], pre + round(window_ms[1] * fs / 1000))
    length = stop - start
    if length < 2:
        raise ValueError("ERAASR window must contain at least two samples inside the trial")

    taper = np.ones(length)
    tail = min(length, max(2, round(fs / 1000)))
    taper[-tail:] = (1 + np.cos(np.linspace(0, np.pi, tail))) / 2
    segment = raw[:, start:stop].astype(np.float64)
    clipped = (segment <= -32768) | (segment >= 32767) | ~np.isfinite(segment)
    baseline = np.median(raw[:, :pre], axis=1)
    centered = segment - baseline[:, None]
    channels = np.arange(raw.shape[2])
    if targets is None:
        targets = channels
    result = ERAASRResult(raw[:, :, targets].astype(np.float32), start, taper, {})
    usable_channels = np.asarray(usable_channels, dtype=bool)
    source_mask = usable_channels & (channels != stim_electrode)
    flat = centered.copy()
    flat[clipped] = 0
    gram_by_trial = flat.transpose(0, 2, 1) @ flat
    total_gram = gram_by_trial.sum(axis=0)
    sums_by_trial = flat.sum(axis=1)
    total_sum = sums_by_trial.sum(axis=0)
    skipped_channel = skipped_trial = 0

    for held_out in range(len(raw)):
        train = np.arange(len(raw)) != held_out
        training = flat[train].reshape(-1, len(channels))
        train_clipped = clipped[train].reshape(training.shape)
        references_ok = source_mask & ~train_clipped.any(axis=0)
        gram = total_gram - gram_by_trial[held_out]
        total = total_sum - sums_by_trial[held_out]
        for local, target in enumerate(targets):
            valid = ~clipped[held_out, :, target]
            if not usable_channels[target]:
                result.traces[held_out, start:stop, local][~valid] = np.nan
                continue
            omit = (target, *exclusions.get(int(target), ()))
            references = np.flatnonzero(references_ok & ~np.isin(channels, omit))
            train_valid = ~train_clipped[:, target]
            coefficients = (
                _channel_weights(training, gram, total, target, references, train_valid, channel_rank)
                if references.size else None
            )
            train_residual = training[:, target].copy()
            held_residual = centered[held_out, :, target].copy()
            if coefficients is None:
                skipped_channel += 1
            else:
                train_residual -= training[:, references] @ coefficients
                held_residual -= flat[held_out][:, references] @ coefficients
                valid &= ~clipped[held_out][:, references].any(axis=1)
            train_residual[~train_valid] = np.nan
            if trial_rank:
                basis = _trial_basis(
                    train_residual.reshape(-1, length),
                    min(trial_rank, np.count_nonzero(valid)), np.max(np.abs(training[:, target])),
                )
                if basis.shape[1] and valid.any():
                    projection = _TrialProjection(basis, valid)
                    held_residual -= projection.predict(held_residual)
                    if keep_projections:
                        result.projections[held_out, target] = projection
                else:
                    skipped_trial += 1

            artifact = centered[held_out, :, target] - held_residual
            output = segment[held_out, :, target] - taper * artifact
            output[~valid] = np.nan
            result.traces[held_out, start:stop, local] = output

    if skipped_channel or skipped_trial:
        warnings.warn(
            f"ERAASR arm {arm_key}: skipped {skipped_channel} channel-stage and {skipped_trial} "
            "trial-stage fits with insufficient usable data or rank (repeat × channel).",
            RuntimeWarning, stacklevel=2,
        )
    return result
