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
    if data.empty or "e1" not in set(data.recording):
        raise ValueError("A usable e1 reference block is required")
    if (data.current_ua <= 0).any() or (data.hits < 0).any() or (data.hits > data.usable_trials).any():
        raise ValueError("Invalid binomial counts or stimulating current")
    return data.groupby(keys, as_index=False)[["hits", "usable_trials"]].sum()


def _fit(counts, polarity, *, draws=1000, tune=1000, chains=4, cores=2, seed=421,
         target_accept=.9, progressbar=False):
    import pymc as pm

    d = _design(counts, polarity)
    pairs = d.stim_electrode.astype(int).astype(str) + ":" + d.listen_electrode.astype(int).astype(str)
    stim, stims = pd.factorize(d.stim_electrode, sort=True)
    listen, listeners = pd.factorize(d.listen_electrode, sort=True)
    pair, labels = pd.factorize(pairs, sort=True)
    coords = dict(stim=stims.to_numpy(dtype=int), listen=listeners.to_numpy(dtype=int), pair=labels)
    blocks = sorted(set(d.recording) - {"e1"})
    if blocks:
        coords["offset_block"] = blocks
    with pm.Model(coords=coords):
        # Integrate out the mean of each Gaussian random-effect vector, absorbing its
        # variance into the intercept. This preserves the prior on every linear predictor.
        variance = 4.0
        effects = 0.0
        for dim, ix in (("stim", stim), ("listen", listen), ("pair", pair)):
            scale = pm.HalfNormal("sd_" + dim, 1)
            size = len(coords[dim])
            variance = variance + scale**2 / size
            if size > 1 and dim == "listen":
                # Thousands of observations inform each listener. Sampling its effect
                # directly avoids a strong posterior correlation with its scale.
                effect = pm.ZeroSumNormal("effect_listen", sigma=scale, dims=dim)
                effects = effects + effect[ix]
            elif size > 1:
                z = pm.ZeroSumNormal("z_" + dim, sigma=1, dims=dim)
                effects = effects + scale * z[ix]
        eta = pm.Normal("intercept", 0, pm.math.sqrt(variance)) + effects
        if polarity:
            high = d.current_ua.eq(2.5).to_numpy(dtype=float)
            phase = d.phase_order.eq("negative-first").to_numpy(dtype=float) - .5
            if set(d.current_ua) != {.5, 2.5} or len(np.unique(phase)) != 2:
                raise ValueError("Polarity fit requires both e1 doses and both phase orders")
            eta = (eta + pm.Normal("high_dose", 0, 1)*high + pm.Normal("phase", 0, 1)*phase
                   + pm.Normal("interaction", 0, 1)*phase*high)
        else:
            if blocks:
                shift = pm.Normal("block_offset", 0, 1, dims="offset_block")
                ix = pd.Index(blocks).get_indexer(d.recording)
                eta = eta + shift[np.maximum(ix, 0)] * (ix >= 0)
            eta = eta + pm.Normal("slope", 0, 1)*np.log(d.current_ua.to_numpy())
        pm.Binomial("hits", n=d.usable_trials.to_numpy(dtype=int), logit_p=eta,
                    observed=d.hits.to_numpy(dtype=int))
        fit = pm.sample(draws=draws, tune=tune, chains=chains, cores=cores, random_seed=seed,
                        target_accept=target_accept, progressbar=progressbar, nuts_sampler="pymc")
    fit.attrs.update(parameterization="centered_listeners_v2", model="polarity" if polarity else "dose", blocks=json.dumps(["e1", *blocks]),
                     levels=json.dumps({k:list(map(str,v)) for k,v in coords.items()}),
                     seed=seed, draws=draws, tune=tune, chains=chains, cores=cores,
                     target_accept=target_accept, method=str(counts.method.iloc[0]),
                     start_ms=float(counts.start_ms.iloc[0]), stop_ms=float(counts.stop_ms.iloc[0]),
                     counts_sha256=hashlib.sha256(counts.to_csv(index=False).encode()).hexdigest())
    return fit


def fit_dose_response(counts, **settings):
    return _fit(counts, False, **settings)


def fit_polarity(counts, **settings):
    return _fit(counts, True, **settings)
