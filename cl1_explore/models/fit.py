"""Hierarchical binomial regression for pooled CL1 sorting outcomes."""
import hashlib
import json

import numpy as np
import pandas as pd


def _design(counts, polarity):
    if len(counts[["method", "start_ms", "stop_ms"]].drop_duplicates()) != 1:
        raise ValueError("Use one correction and response window per fit")
    data = counts.loc[~counts.is_sham & counts.usable_trials.gt(0)].copy()
    keys = ["recording", "stim_electrode", "listen_electrode", "current_ua"]
    if polarity:
        data = data[data.recording.eq("e1")]
        if not data.phase_order.isin(["positive-first", "negative-first"]).all():
            raise ValueError("Missing phase order in e1")
        paired = data.groupby(keys)["phase_order"].transform("nunique").eq(2)
        data = data.loc[paired]
        keys.append("phase_order")
    else:
        # The stimulating electrode as its own listener records mostly artifact that grows with current.
        data = data[data.stim_electrode.ne(data.listen_electrode)]
    if data.empty or "e1" not in set(data.recording):
        raise ValueError("A usable e1 reference block is required")
    if (data.current_ua <= 0).any() or (data.hits < 0).any() or (data.hits > data.usable_trials).any():
        raise ValueError("Invalid binomial counts or stimulating current")
    return data.groupby(keys, as_index=False)[["hits", "usable_trials"]].sum()


DOSE_PARAMETERIZATION = "sham_baseline_pair_slopes_noself_v4"
POLARITY_PARAMETERIZATION = "centered_listeners_v2"
LOG_CURRENT_CENTER = float(np.log(2.0))  # centring the dose term decorrelates pair intercepts and slopes


def _sham_design(counts, recordings):
    sham = counts.loc[counts.is_sham & counts.recording.isin(recordings) & counts.usable_trials.gt(0)]
    return sham.groupby(["recording", "listen_electrode"], as_index=False)[["hits", "usable_trials"]].sum()


def _sample(model, *, sampler, draws, tune, chains, cores, seed, target_accept, progressbar):
    import pymc as pm

    with model:
        return pm.sample(draws=draws, tune=tune, chains=chains, cores=cores, random_seed=seed,
                         target_accept=target_accept, progressbar=progressbar, nuts_sampler=sampler)


def _random_effects(pm, coords, indices, variance=4.0):
    """Stimulating, listening and pair effects on the evoked logit (zero-sum, mean absorbed)."""
    effects = 0.0
    for dim, ix in indices:
        scale = pm.HalfNormal("sd_" + dim, 1)
        size = len(coords[dim])
        # Integrate out the mean of each Gaussian random-effect vector, absorbing its
        # variance into the intercept. This preserves the prior on every linear predictor.
        variance = variance + scale**2 / size
        if size > 1 and dim == "listen":
            # Thousands of observations inform each listener. Sampling its effect
            # directly avoids a strong posterior correlation with its scale.
            effect = pm.ZeroSumNormal("effect_listen", sigma=scale, dims=dim)
            effects = effects + effect[ix]
        elif size > 1:
            z = pm.ZeroSumNormal("z_" + dim, sigma=1, dims=dim)
            effects = effects + scale * z[ix]
    return pm.Normal("intercept", 0, pm.math.sqrt(variance)) + effects


def _fit_dose(counts, *, draws=1000, tune=1000, chains=4, cores=4, seed=421, target_accept=.9,
              progressbar=False, sampler="pymc"):
    """Spontaneous baseline from sham plus a pair-specific evoked dose-response.

    p = b + (1 - b) * expit(alpha_pair + block_offset + slope_pair * (log I - c)), where b is the
    sham-calibrated spontaneous probability for that recording and listening electrode.
    """
    import pymc as pm

    d = _design(counts, False)
    recordings = sorted(set(d.recording))
    sham = _sham_design(counts, recordings)
    pairs = d.stim_electrode.astype(int).astype(str) + ":" + d.listen_electrode.astype(int).astype(str)
    stim, stims = pd.factorize(d.stim_electrode, sort=True)
    listen, listeners = pd.factorize(d.listen_electrode, sort=True)
    pair, labels = pd.factorize(pairs, sort=True)
    base_label = lambda f: f.recording + ":" + f.listen_electrode.astype(int).astype(str)
    baselines = pd.Index(sorted(set(base_label(d)) | set(base_label(sham))))
    coords = dict(stim=stims.to_numpy(dtype=int), listen=listeners.to_numpy(dtype=int), pair=labels,
                  baseline=baselines.to_numpy())
    blocks = sorted(set(recordings) - {"e1"})
    if blocks:
        coords["offset_block"] = blocks
    with pm.Model(coords=coords) as model:
        base = (pm.Normal("baseline_mu", -2, 1.5)
                + pm.HalfNormal("sd_baseline", 1) * pm.Normal("z_baseline", 0, 1, dims="baseline"))
        logit_baseline = pm.Deterministic("logit_baseline", base, dims="baseline")
        if len(sham):
            pm.Binomial("sham_hits", n=sham.usable_trials.to_numpy(dtype=int),
                        logit_p=logit_baseline[baselines.get_indexer(base_label(sham))],
                        observed=sham.hits.to_numpy(dtype=int))
        eta = _random_effects(pm, coords, (("stim", stim), ("listen", listen), ("pair", pair)))
        if blocks:
            shift = pm.Normal("block_offset", 0, 1, dims="offset_block")
            ix = pd.Index(blocks).get_indexer(d.recording)
            eta = eta + shift[np.maximum(ix, 0)] * (ix >= 0)
        pair_slope = (pm.Normal("slope", 0, 1)
                      + pm.HalfNormal("sd_slope", 1) * pm.Normal("z_slope", 0, 1, dims="pair")[pair])
        eta = eta + pair_slope * (np.log(d.current_ua.to_numpy()) - LOG_CURRENT_CENTER)
        b = pm.math.sigmoid(logit_baseline[baselines.get_indexer(base_label(d))])
        p = b + (1 - b) * pm.math.sigmoid(eta)
        pm.Binomial("hits", n=d.usable_trials.to_numpy(dtype=int), p=pm.math.clip(p, 1e-9, 1 - 1e-9),
                    observed=d.hits.to_numpy(dtype=int))
    fit = _sample(model, sampler=sampler, draws=draws, tune=tune, chains=chains, cores=cores, seed=seed,
                  target_accept=target_accept, progressbar=progressbar)
    fit.attrs.update(parameterization=DOSE_PARAMETERIZATION, model="dose", blocks=json.dumps(["e1", *blocks]),
                     levels=json.dumps({k: list(map(str, v)) for k, v in coords.items()}),
                     log_current_center=LOG_CURRENT_CENTER, sampler=sampler,
                     seed=seed, draws=draws, tune=tune, chains=chains, cores=cores,
                     target_accept=target_accept, method=str(counts.method.iloc[0]),
                     start_ms=float(counts.start_ms.iloc[0]), stop_ms=float(counts.stop_ms.iloc[0]),
                     counts_sha256=hashlib.sha256(counts.to_csv(index=False).encode()).hexdigest())
    return fit


def _fit_polarity(counts, *, draws=1000, tune=1000, chains=4, cores=4, seed=421,
                  target_accept=.9, progressbar=False, sampler="pymc"):
    """e1 only: shared phase-order and dose effects on top of the pair hierarchy."""
    import pymc as pm

    d = _design(counts, True)
    pairs = d.stim_electrode.astype(int).astype(str) + ":" + d.listen_electrode.astype(int).astype(str)
    stim, stims = pd.factorize(d.stim_electrode, sort=True)
    listen, listeners = pd.factorize(d.listen_electrode, sort=True)
    pair, labels = pd.factorize(pairs, sort=True)
    coords = dict(stim=stims.to_numpy(dtype=int), listen=listeners.to_numpy(dtype=int), pair=labels)
    high = d.current_ua.eq(2.5).to_numpy(dtype=float)
    phase = d.phase_order.eq("negative-first").to_numpy(dtype=float) - .5
    if set(d.current_ua) != {.5, 2.5} or len(np.unique(phase)) != 2:
        raise ValueError("Polarity fit requires both e1 doses and both phase orders")
    with pm.Model(coords=coords) as model:
        eta = _random_effects(pm, coords, (("stim", stim), ("listen", listen), ("pair", pair)))
        eta = (eta + pm.Normal("high_dose", 0, 1)*high + pm.Normal("phase", 0, 1)*phase
               + pm.Normal("interaction", 0, 1)*phase*high)
        pm.Binomial("hits", n=d.usable_trials.to_numpy(dtype=int), logit_p=eta,
                    observed=d.hits.to_numpy(dtype=int))
    fit = _sample(model, sampler=sampler, draws=draws, tune=tune, chains=chains, cores=cores, seed=seed,
                  target_accept=target_accept, progressbar=progressbar)
    fit.attrs.update(parameterization=POLARITY_PARAMETERIZATION, sampler=sampler, model="polarity",
                     blocks=json.dumps(["e1"]),
                     levels=json.dumps({k: list(map(str, v)) for k, v in coords.items()}),
                     seed=seed, draws=draws, tune=tune, chains=chains, cores=cores,
                     target_accept=target_accept, method=str(counts.method.iloc[0]),
                     start_ms=float(counts.start_ms.iloc[0]), stop_ms=float(counts.stop_ms.iloc[0]),
                     counts_sha256=hashlib.sha256(counts.to_csv(index=False).encode()).hexdigest())
    return fit


def fit_dose_response(counts, **settings):
    return _fit_dose(counts, **settings)


def fit_polarity(counts, **settings):
    return _fit_polarity(counts, **settings)
