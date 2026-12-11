"""Fit and evaluate the candidate-scale error surface used in the study."""

import json
from pathlib import Path
from collections import namedtuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline

CONFIG = json.loads(Path(__file__).with_name("model_config.json").read_text(encoding="utf-8"))
MODEL_ORDER = CONFIG["model_order"]
BASE_SEED = CONFIG["seed"]
ALPHAS = tuple(CONFIG["alphas"])
KEY = ["ConditionID","Alpha"]
Fold = namedtuple("Fold", ["repeat", "fold", "test", "proper", "calibration"])


def candidate_table(geometry, descriptors):
    """Join candidate geometry and current-cloud features by unique ConditionID."""
    table = geometry.merge(descriptors,on="ConditionID",validate="many_to_one")
    if not table.AreaRef.gt(0).all():
        raise ValueError("Each reference area must be positive.")
    table["AreaAE"] = ((table.Area/table.AreaRef-1)*100).abs()
    return table


def input_matrix(data, model_name):
    columns = CONFIG["features"][model_name]
    table = data.assign(ModelAlpha=data.Alpha, LogAlpha=np.log(data.Alpha))
    return table[columns].to_numpy(dtype="float32")


def tree_folds(tree_ids):
    """Return five repeats of five outer folds and disjoint inner roles.

    Tree IDs must identify independent groups. Assign the same ID to any
    observations that must stay together before making these splits.
    """
    ids = np.array(sorted(set(tree_ids)))
    if len(ids)<5:
        raise ValueError("Five-fold CV requires at least five independent groups.")
    for repeat in range(1,6):
        shuffled = ids.copy()
        np.random.default_rng(BASE_SEED+repeat-1).shuffle(shuffled)
        for fold, test in enumerate(np.array_split(shuffled,5),1):
            train = np.setdiff1d(ids,test)
            np.random.default_rng(BASE_SEED+50000+repeat*100+fold).shuffle(train)
            n = len(train)//5
            yield Fold(repeat,fold,test,train[n:],train[:n])


def fit_candidate_model(data, model_name, seed, n_jobs=1):
    """Fit the frozen ExtraTrees configuration on user-supplied training rows."""
    estimator = Pipeline([
        ("imputer",SimpleImputer(strategy="median")),
        ("et",ExtraTreesRegressor(**CONFIG["estimator"],random_state=seed,n_jobs=n_jobs)),
    ])
    return estimator.fit(input_matrix(data,model_name),data.AreaAE.to_numpy())


def predict_candidates(estimator, data, model_name):
    """Predict absolute relative surface-area error (%) for each candidate row."""
    result = data.copy()
    result["Risk"] = np.maximum(0,estimator.predict(input_matrix(data,model_name)))
    return result


def validate_candidate_groups(data):
    if data.duplicated(KEY).any() or data.ConditionID.isna().any():
        raise ValueError("ConditionID × Alpha must uniquely identify a candidate.")
    groups = data.sort_values("Alpha").groupby("ConditionID").Alpha.agg(tuple)
    if not groups.map(lambda values: values == ALPHAS).all():
        raise ValueError("Each condition requires all five candidate scales.")
    if "TreeID" in data and (data.TreeID.isna().any() or not data.groupby("ConditionID").TreeID.nunique().eq(1).all()):
        raise ValueError("Each condition requires one consistent tree group.")


def candidate_oof(data, model_name, n_jobs=1, strict=False):
    """Return outer-test predictions, and inner-calibration rows for strict runs.

    Standard estimates fit on all outer-training trees. Strict screening fits
    only on proper-training trees. A single fitted fold model predicts both its
    calibration and test trees. Pass the result to strict_outer_screening.
    """
    validate_candidate_groups(data)
    if strict and model_name=="Density-only":
        raise ValueError("The study performed strict screening for Transfer and Full-quality.")
    index = MODEL_ORDER.index(model_name)+1
    results = []
    for group in tree_folds(data.TreeID):
        test = data.TreeID.isin(group.test)
        inner = data.TreeID.isin(group.calibration)
        seed = BASE_SEED + group.repeat*10000 + group.fold*100 + index
        if strict and not inner.any():
            raise ValueError("The calibration fold is empty.")
        train = data.TreeID.isin(group.proper) if strict else ~test
        evaluate = test | inner if strict else test
        estimator = fit_candidate_model(data.loc[train],model_name,seed+(500000 if strict else 0),n_jobs)
        predicted = predict_candidates(estimator,data.loc[evaluate],model_name)
        roles = np.where(predicted.TreeID.isin(group.test),"strict_test","strict_calibration") if strict else "standard_test"
        results.append(predicted.assign(Repeat=group.repeat,Fold=group.fold,Role=roles))
    return pd.concat(results,ignore_index=True)


def consensus_oof(oof):
    """Average the five held-out candidate predictions before selecting Alpha."""
    grouped = oof.groupby(KEY,as_index=False)
    if not oof.Role.eq("standard_test").all() or not grouped.Repeat.nunique().Repeat.eq(5).all() or not grouped.size()["size"].eq(5).all():
        raise ValueError("Consensus requires one standard-test prediction per repeat and candidate.")
    metadata = oof.drop(columns=["Risk","Repeat","Fold","Role"]).drop_duplicates(KEY)
    return metadata.merge(grouped.Risk.mean(),on=KEY,validate="one_to_one")


def candidate_metrics(predicted):
    """Evaluate error-prediction accuracy in percentage points and score units."""
    actual, risk = predicted.AreaAE, predicted.Risk
    discrepancy = (risk-actual).abs()
    return dict(MAE_risk_pp=discrepancy.mean(), MdAE_risk_pp=discrepancy.median(),
                RMSE_risk_pp=np.sqrt((discrepancy**2).mean()),
                R2_risk=r2_score(actual,risk), Spearman_risk=spearmanr(risk,actual).statistic)


def fit_deployment(data, model_name, n_jobs=1):
    """Fit on development trees and use predict_candidates on held-out data."""
    validate_candidate_groups(data)
    seed = BASE_SEED+900000+MODEL_ORDER.index(model_name)+1
    return fit_candidate_model(data,model_name,seed,n_jobs)

