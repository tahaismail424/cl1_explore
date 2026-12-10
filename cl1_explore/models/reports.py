"""Draw-wise dose thresholds, sham enrichment, polarity and prospective trial counts."""
import json
from math import ceil

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm


def trials_for_change(p_reference, *, change=.20, power=.80, alpha=.05, usable_fraction=1.):
    """Two independent equal-sized groups, pooled-null normal approximation."""
    p, q = p_reference, p_reference + change
    if not (0 <= p <= 1 and 0 <= q <= 1 and change != 0 and .5 < power < 1
            and 0 < alpha < 1 and 0 < usable_fraction <= 1):
        raise ValueError("Invalid probabilities, change, power, alpha or usable fraction")
    mid = (p + q)/2
    n = ceil(((norm.isf(alpha/2)*np.sqrt(2*mid*(1-mid))
               + norm.ppf(power)*np.sqrt(p*(1-p)+q*(1-q)))/change)**2)
    recorded = ceil(n/usable_fraction)
    return dict(reference=p, alternative=q, power=power, alpha=alpha, usable_fraction=usable_fraction,
                usable_per_group=n, recorded_per_group=recorded,
                recorded_total=2*recorded)


def discoveries(null_probability, alpha=.05):
    """Largest prefix with posterior expected false discovery proportion <= alpha."""
    p = np.asarray(null_probability, dtype=float)
    if not 0 < alpha < 1 or ((p[np.isfinite(p)] < 0) | (p[np.isfinite(p)] > 1)).any():
        raise ValueError("Invalid probabilities")
    order = np.flatnonzero(np.isfinite(p))
    order = order[np.argsort(p[order], kind="stable")]
    keep = np.cumsum(p[order]) <= alpha*np.arange(1,len(order)+1)
    selected = np.zeros(len(p), dtype=bool)
    selected[order[keep]] = True
    return selected


def threshold_draws(intercept, slope):
    """First P>=0.5 on [0.5,9]. Signed infinities encode left/right censoring."""
    intercept, slope = np.broadcast_arrays(intercept, slope)
    above = intercept + slope*np.log(.5) >= 0
    crosses = ~above & (slope > 0) & (intercept + slope*np.log(9) >= 0)
    out = np.full(intercept.shape, np.inf)
    out[above] = -np.inf
    out[crosses] = np.exp(-intercept[crosses]/slope[crosses])
    return out


class DoseReport:
    """Read saved PyMC posterior draws without constructing or resampling a model."""

    def __init__(self, fit):
        self.fit = fit
        self.p = fit.posterior.dataset.stack(sample=("chain", "draw")).load()
        stored_levels = json.loads(fit.attrs.get("levels", "{}"))
        levels = {dim: self.p[dim].values if dim in self.p.coords else stored_levels[dim]
                  for dim in ("stim", "listen", "pair")}
        self.pairs = [tuple(map(int, s.split(":"))) for s in levels["pair"]]
        self.blocks = json.loads(fit.attrs["blocks"])
        self._pair_set = set(self.pairs)
        self._indices = {dim: {(label if dim == "pair" else int(label)): i
                               for i,label in enumerate(values)} for dim,values in levels.items()}
        self._effects = {dim: (self.p["sd_"+dim].values * self.p["z_"+dim].values
                               if "z_"+dim in self.p else np.zeros((1,self.p.sizes["sample"])))
                         for dim in self._indices}

        if "effect_listen" in self.p:
            self._effects["listen"] = self.p.effect_listen.values
        # v3 dose fits: centred log current, pair-specific slopes and a sham baseline.
        self.center = float(fit.attrs.get("log_current_center", 0.0))
        self._baselines = ({label: i for i, label in enumerate(self.p.baseline.values)}
                           if "logit_baseline" in self.p else {})

    def _base(self, stim, listen):
        pair = f"{int(stim)}:{int(listen)}"
        return (self.p.intercept.values + self._effects["stim"][self._indices["stim"][stim]]
                + self._effects["listen"][self._indices["listen"][listen]]
                + self._effects["pair"][self._indices["pair"][pair]])

    def slope(self, stim, listen):
        """Per-draw dose slope for one pair (the shared slope in fits without pair slopes)."""
        if "z_slope" not in self.p:
            return self.p.slope.values
        i = self._indices["pair"][f"{int(stim)}:{int(listen)}"]
        return self.p.slope.values + self.p.sd_slope.values * self.p.z_slope.values[i]

    def baseline(self, block, listen):
        """Per-draw spontaneous probability for one recording and listening electrode, or 0."""
        i = self._baselines.get(f"{block}:{int(listen)}")
        return 0.0 if i is None else expit(self.p.logit_baseline.values[i])

    def evoked(self, stim, listen, current, block):
        """Per-draw evoked probability (the part above the sham baseline)."""
        shift = 0 if block == "e1" else self.p.block_offset.sel(offset_block=block).values
        return expit(self._base(stim, listen) + shift
                     + self.slope(stim, listen) * (np.log(current) - self.center))

    def predict(self, stim, listen, current, block, *, phase_order=None):
        """Return one probability per posterior draw at the requested setting."""
        if block not in self.blocks or current <= 0:
            raise ValueError("Unknown block or nonpositive current")
        eta = self._base(stim, listen)
        if self.fit.attrs["model"] == "dose":
            if phase_order is not None:
                raise ValueError("Use the polarity fit for phase-specific predictions")
            b = self.baseline(block, listen)
            return b + (1 - b) * self.evoked(stim, listen, current, block)
        if current not in (.5, 2.5) or phase_order not in ("negative-first", "positive-first"):
            raise ValueError("A matched e1 dose and phase order are required")
        high = int(current == 2.5)
        phase = .5 if phase_order == "negative-first" else -.5
        return expit(eta + high*self.p.high_dose.values
                     + phase*(self.p.phase.values + high*self.p.interaction.values))

    def thresholds(self, level=.5):
        """Current at which the evoked probability reaches `level` (e1 reference), per draw summaries."""
        if not 0 < level < 1:
            raise ValueError("level must be between 0 and 1")
        offset = np.log(level / (1 - level))
        rows = []
        for stim, listen in self.pairs:
            slope = self.slope(stim, listen)
            t = threshold_draws(self._base(stim,listen) - slope*self.center - offset, slope)
            low, med, high = np.quantile(t,[.025,.5,.975],method="inverted_cdf")
            rows.append((stim,listen,low,med,high,np.mean(t == -np.inf),
                         np.isfinite(t).mean(),np.mean(t == np.inf),med > 2.5))
        return pd.DataFrame(rows,columns=["stim_electrode","listen_electrode","lower_ua","median_ua",
            "upper_ua","p_at_or_below_0.5","p_in_range","p_above_9_or_unreached","median_beyond_e1_range"])

    def dose_discoveries(self, *, alpha=.05, block="e1"):
        """Pairs whose response increases with current: null = pair slope <= 0, Bayesian FDR."""
        rows = []
        for stim, listen in self.pairs:
            slope = self.slope(stim, listen)
            lift = 100*(self.evoked(stim, listen, 9., block) - self.evoked(stim, listen, .5, block))
            rows.append((stim, listen, *np.quantile(slope, [.025, .5, .975]), np.mean(slope <= 0),
                         *np.quantile(lift, [.025, .5, .975])))
        result = pd.DataFrame(rows, columns=["stim_electrode", "listen_electrode", "slope_lower",
            "slope_median", "slope_upper", "p_null", "lift_lower_pp", "lift_median_pp", "lift_upper_pp"])
        result["discovered"] = discoveries(result.p_null, alpha)
        return result

    def sham_discoveries(self, counts, *, block="hv2", current=8., margin=.10, alpha=.05, seed=421):
        d = counts[counts.recording.eq(block)]
        if d.empty:
            raise ValueError(f"Missing matched block {block}")
        sham = d[d.is_sham].set_index("listen_electrode")
        if sham.index.has_duplicates:
            raise ValueError("Sham must occur once per block and listener")
        rng = np.random.default_rng(seed)
        controls = {ch:rng.beta(r.hits+.5,r.usable_trials-r.hits+.5,size=self.p.sizes["sample"])
                    for ch,r in sham.iterrows() if r.usable_trials > 0}
        rows = []
        for r in d[~d.is_sham & d.current_ua.eq(current)].itertuples():
            ch = r.listen_electrode
            row = dict(stim_electrode=r.stim_electrode,listen_electrode=ch,stim_hits=r.hits,
                       stim_n=r.usable_trials,sham_hits=sham.loc[ch,"hits"],sham_n=sham.loc[ch,"usable_trials"],
                       excess_lower=np.nan,excess_median=np.nan,excess_upper=np.nan,p_null=np.nan)
            if ch in controls and r.usable_trials and (int(r.stim_electrode),ch) in self._pair_set:
                delta = self.predict(int(r.stim_electrode),ch,current,block)-controls[ch]
                row["excess_lower"],row["excess_median"],row["excess_upper"] = np.quantile(delta,[.025,.5,.975])
                row["p_null"] = np.mean(delta < margin)
            rows.append(row)
        result = pd.DataFrame(rows)
        if result.empty:
            raise ValueError("No observed pair at requested discovery dose")
        result["discovered"] = discoveries(result.p_null,alpha)
        return result

    def polarity_contrasts(self, counts):
        d = counts[counts.recording.eq("e1") & ~counts.is_sham].set_index(
            ["stim_electrode","listen_electrode","current_ua","phase_order"])
        rows = []
        for current in (.5,2.5):
            total = np.zeros(self.p.sizes["sample"])
            n = 0
            for stim, listen in self.pairs:
                key = (stim,listen,current)
                if any((*key,ph) not in d.index for ph in ("negative-first","positive-first")):
                    continue
                neg,pos = (d.loc[(*key,ph)] for ph in ("negative-first","positive-first"))
                if min(neg.usable_trials,pos.usable_trials) == 0:
                    continue
                delta = 100*(self.predict(stim,listen,current,"e1",phase_order="negative-first")
                             -self.predict(stim,listen,current,"e1",phase_order="positive-first"))
                total += delta
                n += 1
                rows.append((*key,*np.quantile(delta,[.025,.5,.975]),neg.hits,neg.usable_trials,
                             pos.hits,pos.usable_trials,"pair"))
            if n:
                rows.append((None,None,current,*np.quantile(total/n,[.025,.5,.975]),
                             None,None,None,None,"equal_pair_mean"))
        return pd.DataFrame(rows,columns=["stim_electrode","listen_electrode","current_ua","lower_pp",
            "median_pp","upper_pp","negative_hits","negative_n","positive_hits","positive_n","scope"])

    def trial_plan(self, stim, listen, current, block, *, change=.20, phase_order=None, **settings):
        p = self.predict(stim,listen,current,block,phase_order=phase_order)
        feasible = (p+change >= 0) & (p+change <= 1)
        result = dict(feasible_fraction=feasible.mean(), reference_median=np.median(p),
                      change=change, conditional_n_lower=np.nan,conditional_n_median=np.nan,
                      conditional_n_upper=np.nan)
        if feasible.any():
            sizes = [trials_for_change(x,change=change,**settings)["recorded_per_group"] for x in p[feasible]]
            result["conditional_n_lower"],result["conditional_n_median"],result["conditional_n_upper"] = (
                np.quantile(sizes,[.025,.5,.975],method="inverted_cdf"))
        return result
