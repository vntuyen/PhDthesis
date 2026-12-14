# -*- coding: utf-8 -*-
"""
tabtreat.py
===========
TabTreat: treatment recommendation from Residual Cancer Burden (RCB) with one
context for each therapy plan (thesis Chapter 6, Section "TabTreat:
Recommendation from Residual Cancer Burden", Algorithm "TabTreat").

Mechanism (Equations treat_context, treat_predict and treat_rule):

  1. Context for each plan. For every therapy plan a in {TP1, TP2, TP3, TP4},
     the context D_a holds only the training patients who received plan a.
  2. Outcome prediction. The same pre-trained TabPFN regressor f_theta
     (TabPFN-3 regression checkpoint, fixed weights) is conditioned on each
     context in turn and predicts the RCB score of every test patient under
     every plan: m_a(x) = f_theta(x; D_a). Only the context changes between
     plans; theta is never updated. This is the in-context form of the
     T-learner, and no treatment indicator is manipulated at prediction time.
     (In the TabPFN API, `fit` only stores the context; it does not train.)
  3. Recommendation. Lower RCB is a better pathological response, so the plan
     with the lowest predicted score is recommended: argmin_a m_a(x).

Two evaluation SCENARIOS use the same mechanism:

  - "cv"  (recommend_tabtreat_cv): repeated five-fold cross-validation. One
          seed per repeated run (set by run_experiments.py through
          config.set_seed), so each fold uses a single prediction per plan.

  - "ood" (recommend_tabtreat_ood): external validation, TransNEO as the
          context cohort and ARTemis as the test cohort. The 40 non-treatment
          features with the highest F-scores on TransNEO are retained, and
          predictions are averaged over five seeds, because the evaluation
          has one fixed split rather than repeated folds.

A plan with fewer than MIN_ARM_SAMPLES (5) patients in the training data has
no context; its prediction is the mean outcome of the training data.
"""

import numpy as np
import pandas as pd

import config

# Minimum number of training patients a plan needs to form a context.
# Plans below this threshold fall back to the mean outcome of the training data.
MIN_ARM_SAMPLES = 5

# ---- OOD-only settings (see module docstring) ----
OOD_ENSEMBLE_SEEDS = config.REPEAT_SEEDS  # reuse the same 5 seeds as repeated-CV
OOD_MAX_FEATURES = 40


def _make_tabpfn(seed: int = None):
    """The pre-trained predictor f_theta (fixed weights, pre-training limits off)."""
    # Imported lazily so that running only the baselines (e.g. --methods CTR)
    # does not require tabpfn/torch to be importable.
    from tabpfn import TabPFNRegressor
    return TabPFNRegressor(
        model_path=config.TABPFN_CKPT_PATH,
        device=config.TABPFN_DEVICE,
        ignore_pretraining_limits=True,
        random_state=seed if seed is not None else config.SEED,
    )


def _select_features_for_tabpfn(X_train, y_train, treatment_plans, max_non_tp=OOD_MAX_FEATURES):
    """Select top non-TP features by F-score; always retain TP columns."""
    from sklearn.feature_selection import f_regression
    non_tp = [c for c in X_train.columns if c not in treatment_plans]
    tp_cols = [c for c in X_train.columns if c in treatment_plans]
    if len(non_tp) <= max_non_tp:
        return list(X_train.columns)
    f_scores, _ = f_regression(X_train[non_tp].fillna(0), y_train)
    top_idx = np.argsort(f_scores)[::-1][:max_non_tp]
    return [non_tp[i] for i in sorted(top_idx)] + tp_cols


# ============================================================
# Scenario 1: CV -- one seed per repeated run
# ============================================================

def recommend_tabtreat_cv(X_train, y_train, X_test, treatment_plans):
    """
    TabTreat for the repeated k-fold CV scenario: one context per therapy
    plan, each evaluated once per fold with the run's seed. Run-to-run
    variance comes from the outer repeated-CV seed loop in run_experiments.py,
    so no inner averaging over seeds is needed here.
    """
    feature_cols = [c for c in X_train.columns if c not in treatment_plans]
    predicted_outcomes = pd.DataFrame(index=X_test.index)

    for tp in treatment_plans:
        mask = X_train[tp] == 1
        n_arm = int(mask.sum())
        if n_arm < MIN_ARM_SAMPLES:
            predicted_outcomes[tp] = float(y_train.mean())
            print(f"      [TabTreat/cv] {tp}: {n_arm} train samples < {MIN_ARM_SAMPLES} → mean fallback")
            continue
        m = _make_tabpfn()
        m.fit(  # store the context D_a; theta is not updated
            X_train.loc[mask, feature_cols].values,
            y_train[mask].values,
        )
        predicted_outcomes[tp] = m.predict(X_test[feature_cols].values)

    predicted_outcomes["REC_TP"] = predicted_outcomes.idxmin(axis=1)
    return predicted_outcomes


# ============================================================
# Scenario 2: OOD (external validation) -- 40 F-score features, five seeds
# ============================================================

def recommend_tabtreat_ood(X_train, y_train, X_test, treatment_plans):
    """
    TabTreat for the external validation setting (TransNEO context, ARTemis
    test): same mechanism as the CV scenario, plus (a) retaining the 40
    non-treatment features with the highest F-scores on TransNEO, to improve
    robustness under distribution shift, and (b) averaging the predictions
    over five seeds, because the evaluation has one fixed split rather than
    repeated folds. Nothing is fitted on ARTemis.
    """
    selected_cols = _select_features_for_tabpfn(X_train, y_train, treatment_plans)
    X_tr_sel = X_train[selected_cols]
    X_te_sel = X_test[selected_cols]
    feature_cols = [c for c in selected_cols if c not in treatment_plans]

    sum_preds = {tp: np.zeros(len(X_te_sel)) for tp in treatment_plans}
    n_used = {tp: 0 for tp in treatment_plans}

    for seed in OOD_ENSEMBLE_SEEDS:
        for tp in treatment_plans:
            mask = X_tr_sel[tp] == 1
            n_arm = int(mask.sum())
            if n_arm < MIN_ARM_SAMPLES:
                sum_preds[tp] += float(y_train.mean())
                n_used[tp] += 1
                continue
            m = _make_tabpfn(seed=seed)
            m.fit(  # store the context D_a; theta is not updated
                X_tr_sel.loc[mask, feature_cols].values,
                y_train[mask].values,
            )
            sum_preds[tp] += m.predict(X_te_sel[feature_cols].values)
            n_used[tp] += 1

    predicted_outcomes = pd.DataFrame(index=X_test.index)
    for tp in treatment_plans:
        n = max(n_used[tp], 1)
        predicted_outcomes[tp] = sum_preds[tp] / n

    predicted_outcomes["REC_TP"] = predicted_outcomes.idxmin(axis=1)
    return predicted_outcomes


def get_tabtreat_fn(scenario: str):
    """Return the appropriate TabTreat recommend_fn for a dataset's scenario."""
    if scenario == "ood":
        return recommend_tabtreat_ood
    return recommend_tabtreat_cv
