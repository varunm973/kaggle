from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def evaluate_classifier(y_true, y_pred, y_proba=None) -> Dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }

    if y_proba is not None:
        metrics["roc_auc"] = safe_auroc(y_true=y_true, y_score=y_proba)

    return metrics


def safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    y_score = np.asarray(y_score)

    if y_score.ndim > 1:
        if y_score.shape[1] < 2:
            y_score = y_score.reshape(-1)
        else:
            y_score = y_score[:, 1]
    else:
        y_score = y_score.reshape(-1)

    valid = np.isfinite(y_true) & np.isfinite(y_score)
    y_true = y_true[valid]
    y_score = y_score[valid]

    if y_true.size < 2 or np.unique(y_true).size < 2:
        return float("nan")

    try:
        return float(roc_auc_score(y_true.astype(int), y_score.astype(float)))
    except ValueError:
        return float("nan")


def concordance_index_proxy(
    outcome_event: np.ndarray,
    risk_score: np.ndarray,
    time_to_event_proxy: np.ndarray | None = None,
) -> float:
    event = np.asarray(outcome_event).reshape(-1).astype(int)
    risk = np.asarray(risk_score).reshape(-1).astype(float)

    if time_to_event_proxy is None:
        # If event happened, treat as earlier event than censored samples.
        time_proxy = np.where(event == 1, 0.0, 1.0)
    else:
        time_proxy = np.asarray(time_to_event_proxy).reshape(-1).astype(float)

    n = min(len(event), len(risk), len(time_proxy))
    event = event[:n]
    risk = risk[:n]
    time_proxy = time_proxy[:n]

    valid = np.isfinite(event) & np.isfinite(risk) & np.isfinite(time_proxy)
    event = event[valid]
    risk = risk[valid]
    time_proxy = time_proxy[valid]

    if len(event) < 2:
        return float("nan")

    concordant = 0.0
    comparable = 0.0

    for i in range(len(event)):
        for j in range(i + 1, len(event)):
            ti, tj = time_proxy[i], time_proxy[j]
            ei, ej = event[i], event[j]

            if ti == tj:
                continue

            if ti < tj and ei == 1:
                comparable += 1.0
                if risk[i] > risk[j]:
                    concordant += 1.0
                elif risk[i] == risk[j]:
                    concordant += 0.5
            elif tj < ti and ej == 1:
                comparable += 1.0
                if risk[j] > risk[i]:
                    concordant += 1.0
                elif risk[i] == risk[j]:
                    concordant += 0.5

    if comparable == 0:
        return float("nan")

    return float(concordant / comparable)


def empirical_action_propensity(actions: np.ndarray, min_prob: float = 1e-3) -> np.ndarray:
    actions = np.asarray(actions).reshape(-1)
    if actions.size == 0:
        return np.asarray([], dtype=float)

    uniques, counts = np.unique(actions, return_counts=True)
    freq = {a: c / float(actions.size) for a, c in zip(uniques, counts)}
    propensity = np.array([freq.get(a, 0.0) for a in actions], dtype=float)
    return np.clip(propensity, min_prob, 1.0)


def estimate_off_policy_ips_wis(
    rewards: np.ndarray,
    behavior_actions: np.ndarray,
    target_actions: np.ndarray,
    behavior_propensity: np.ndarray | None = None,
    min_prob: float = 1e-3,
) -> Dict[str, float]:
    r = np.asarray(rewards).reshape(-1).astype(float)
    a = np.asarray(behavior_actions).reshape(-1)
    pi = np.asarray(target_actions).reshape(-1)
    n = min(len(r), len(a), len(pi))

    r = r[:n]
    a = a[:n]
    pi = pi[:n]

    if n == 0:
        return {"ips": float("nan"), "wis": float("nan"), "effective_sample_size": 0.0}

    if behavior_propensity is None:
        p = empirical_action_propensity(a, min_prob=min_prob)
    else:
        p = np.asarray(behavior_propensity).reshape(-1).astype(float)[:n]
        p = np.clip(p, min_prob, 1.0)

    match = (a == pi).astype(float)
    w = match / p

    valid = np.isfinite(r) & np.isfinite(w)
    r = r[valid]
    w = w[valid]

    if r.size == 0:
        return {"ips": float("nan"), "wis": float("nan"), "effective_sample_size": 0.0}

    ips = float(np.mean(w * r))
    denom = float(np.sum(w))
    wis = float(np.sum(w * r) / denom) if denom > 0 else float("nan")

    ess_denom = float(np.sum(w ** 2))
    ess = float((np.sum(w) ** 2) / ess_denom) if ess_denom > 0 else 0.0
    return {"ips": ips, "wis": wis, "effective_sample_size": ess}


def evaluate_digital_twin_metrics(
    outcome_event: np.ndarray,
    risk_score_under_target_policy: np.ndarray,
    behavior_actions: np.ndarray,
    target_actions: np.ndarray,
    time_to_event_proxy: np.ndarray | None = None,
) -> Dict[str, object]:
    outcome_event = np.asarray(outcome_event).reshape(-1).astype(float)
    risk_score_under_target_policy = np.asarray(risk_score_under_target_policy).reshape(-1).astype(float)
    behavior_actions = np.asarray(behavior_actions).reshape(-1)
    target_actions = np.asarray(target_actions).reshape(-1)

    n = min(
        len(outcome_event),
        len(risk_score_under_target_policy),
        len(behavior_actions),
        len(target_actions),
    )

    y = outcome_event[:n]
    risk = risk_score_under_target_policy[:n]
    a = behavior_actions[:n]
    pi = target_actions[:n]
    t = None
    if time_to_event_proxy is not None:
        t = np.asarray(time_to_event_proxy).reshape(-1)[:n]

    notes: List[str] = []
    if n < 10:
        notes.append("Tiny evaluation sample; metrics may be unstable.")
    if np.unique(y[~np.isnan(y)]).size < 2:
        notes.append("Outcome has a single class; AUROC may be NaN.")

    auroc = safe_auroc(y_true=y, y_score=risk)
    c_index = concordance_index_proxy(outcome_event=y, risk_score=risk, time_to_event_proxy=t)

    rewards = 1.0 - np.clip(y, 0.0, 1.0)
    policy_value = float(np.nanmean(1.0 - np.clip(risk, 0.0, 1.0))) if len(risk) else float("nan")
    ope = estimate_off_policy_ips_wis(
        rewards=rewards,
        behavior_actions=a,
        target_actions=pi,
    )

    if np.isnan(c_index):
        notes.append("Proxy C-index undefined due to insufficient comparable pairs.")
    if np.isnan(ope["wis"]):
        notes.append("WIS undefined because policy has no overlap with behavior data.")

    return {
        "n_samples": int(n),
        "auroc_adverse_outcome": float(auroc),
        "c_index_proxy": float(c_index),
        "policy_value_survival": float(policy_value),
        "off_policy_ips": float(ope["ips"]),
        "off_policy_wis": float(ope["wis"]),
        "off_policy_effective_sample_size": float(ope["effective_sample_size"]),
        "notes": notes,
    }


def summarize_temporal_mse(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    return {"mse": mse, "rmse": rmse}


def summarize_uplift(uplift: np.ndarray) -> Dict[str, float]:
    uplift = np.asarray(uplift)
    return {
        "uplift_mean": float(np.mean(uplift)),
        "uplift_median": float(np.median(uplift)),
        "uplift_p90": float(np.percentile(uplift, 90)),
    }
