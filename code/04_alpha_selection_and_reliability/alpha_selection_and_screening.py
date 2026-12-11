"""Whole-tree Alpha selection and the development or target screening rule."""

import numpy as np
import pandas as pd

ALPHAS = (0.02, 0.03, 0.05, 0.075, 0.75)
TRANSFER_DEPLOYMENT_THRESHOLD = 16.532400060474465  # Reported as 16.5324%.
DOMAIN_COLUMNS = (
    "nn_median_m", "voxel_occupancy_fraction", "voxel_entropy_occupied",
    "z_profile_entropy", "z_edge_imbalance", "height_to_horizontal_scale",
)


def select_alpha(candidates):
    """Select one row per ConditionID from a five-row Alpha and Risk table."""
    data = candidates.reset_index(drop=True).copy()
    data["Risk"] = np.maximum(0, data.Risk.to_numpy())
    if not np.isfinite(data.Risk).all():
        raise ValueError("Candidate Risk must be finite.")
    ordered = data.sort_values(["ConditionID", "Alpha"])
    grids = ordered.groupby("ConditionID").Alpha.agg(tuple)
    if not grids.map(lambda grid: grid == ALPHAS).all() or ordered.ConditionID.isna().any():
        raise ValueError("Each condition requires all five distinct candidate scales.")
    return ordered.loc[ordered.groupby("ConditionID").Risk.idxmin()].reset_index(drop=True)


def calibrate_threshold(calibration, allowed=None):
    """Find the largest qualifying grid rank using observed AreaAE (%).

    Risk and ConditionID order ties. Both the ranked prefix and the set
    accepted at the resulting threshold, including ties, must attain at least 90% Within-20.
    Optional allowed is a positional mask from the development feature gate.
    """
    if allowed is not None:
        calibration = calibration.iloc[np.asarray(allowed, dtype=bool)]
    data = calibration.sort_values(["Risk", "ConditionID"])
    if data.ConditionID.duplicated().any():
        raise ValueError("Calibration uses one selected candidate per condition.")
    if not np.isfinite(data[["Risk","AreaAE"]].to_numpy()).all():
        raise ValueError("Calibration requires finite selected risks and observed errors.")
    risk = data.Risk.to_numpy()
    correct = (data.AreaAE.to_numpy() <= 20).cumsum()
    result = dict(threshold=None, rank_accepted=0, threshold_accepted=0,
                  rank_within20=None, threshold_within20=None)
    for pct in range(5,101,5):
        n = len(data)*pct//100
        if not n:
            continue
        cut = risk[n-1]
        tied = np.searchsorted(risk,cut,side="right")
        if correct[n-1]/n >= .90 and correct[tied-1]/tied >= .90:
            result = dict(threshold=float(cut), rank_accepted=n,
                          threshold_accepted=int(tied), rank_within20=float(correct[n-1]/n),
                          threshold_within20=float(correct[tied-1]/tied))
    return result


def screen(selected, threshold, allowed=None):
    """Accept Risk <= threshold and optionally require domain eligibility."""
    result = selected.copy()
    result["RiskCut"] = np.nan if threshold is None else threshold
    accepted = np.zeros(len(result),dtype=bool) if threshold is None else result.Risk.le(threshold).to_numpy()
    if allowed is not None:
        accepted &= np.asarray(allowed,dtype=bool)
    result["Accepted"] = accepted
    return result


def development_bounds(descriptors):
    """Fit the fixed 1st and 99th percentiles on development states only."""
    data = descriptors.drop_duplicates("ConditionID")
    if "Mechanism" in data:
        data = data[data.Mechanism.ne("Full")]
    if data.empty:
        raise ValueError("Provide degraded development states for the feature bounds.")
    bounds = data[list(DOMAIN_COLUMNS)].quantile([.01,.99]).T
    bounds.columns = ["A_p01","A_p99"]
    return bounds


def domain_allowed(descriptors,bounds):
    """Return True when at most one of the six features exceeds its bounds."""
    data = descriptors[list(DOMAIN_COLUMNS)]
    outside = data.lt(bounds.A_p01,axis="columns") | data.gt(bounds.A_p99,axis="columns")
    return outside.sum(axis=1).lt(2)


def target_splits(tree_ids, calibration_fraction):
    """Generate the target-domain tree-level half or third splits from S4.4."""
    if calibration_fraction not in (1/2,1/3):
        raise ValueError("Use one-half or one-third calibration.")
    ids = np.array(sorted(set(tree_ids)))
    if len(ids)<2:
        raise ValueError("Target calibration needs at least two trees.")
    n_cal = int(np.floor(len(ids)*calibration_fraction+.5))
    for repeat in range(60):
        seed = 202612080+repeat
        ordered = np.random.default_rng(seed).permutation(ids)
        yield repeat, seed, ordered[:n_cal], ordered[n_cal:]


def apply_local_threshold(calibration, test, bounds=None):
    """Recalibrate a frozen predictor on disjoint reference-bearing trees."""
    if set(calibration.TreeID) & set(test.TreeID):
        raise ValueError("A tree cannot belong to both local calibration and test sets.")
    cal_allowed = None if bounds is None else domain_allowed(calibration,bounds)
    test_allowed = None if bounds is None else domain_allowed(test,bounds)
    rule = calibrate_threshold(calibration,cal_allowed)
    return rule, screen(test,rule["threshold"],test_allowed)




def strict_outer_screening(oof):
    """Calibrate within each outer fold and screen that fold's test trees."""
    selected = []
    cuts = []
    for (repeat,fold), part in oof.groupby(["Repeat","Fold"]):
        cal = part[part.Role.eq("strict_calibration")]
        test = part[part.Role.eq("strict_test")]
        rule, result = apply_local_threshold(select_alpha(cal),select_alpha(test))
        selected.append(result)
        cuts.append(dict(Repeat=repeat,Fold=fold,**rule))
    return pd.concat(selected,ignore_index=True), pd.DataFrame(cuts)

