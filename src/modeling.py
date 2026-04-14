from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import re

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler


def build_model(config: Dict):
    model_type = config["model"].get("type", "logistic_regression")

    if model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            random_state=config["project"]["random_seed"],
        )

    return LogisticRegression(
        max_iter=config["model"].get("max_iter", 300),
        random_state=config["project"]["random_seed"],
    )


def build_torch_baseline(input_dim: int) -> nn.Module:
    # Small neural baseline for future sequence/state modeling experiments.
    return nn.Sequential(
        nn.Linear(input_dim, 32),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(32, 1),
        nn.Sigmoid(),
    )


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_snapshot_matrix(df: pd.DataFrame, config: Dict) -> Tuple[np.ndarray, pd.DataFrame]:
    feature_columns = config["features"]["categorical"] + config["features"]["numeric"]
    snapshot = df[feature_columns].copy()

    for col in config["features"]["numeric"]:
        snapshot[col] = pd.to_numeric(snapshot[col], errors="coerce")

    snapshot = snapshot.dropna(axis=0)
    encoded = pd.get_dummies(snapshot, columns=config["features"]["categorical"], drop_first=False)

    scaler = StandardScaler()
    for col in config["features"]["numeric"]:
        if col in encoded.columns:
            encoded[col] = scaler.fit_transform(encoded[[col]])

    return encoded.values.astype(np.float32), snapshot


class TabularVAE(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 32, hidden_dim: int = 96) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(hidden_dim, latent_dim)
        self.logvar_head = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.mu_head(h), self.logvar_head(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar, z


def vae_loss(
    recon_x: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    recon = nn.functional.mse_loss(recon_x, x, reduction="mean")
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    total = recon + beta * kl
    return total, recon, kl


def train_tabular_vae(
    x_matrix: np.ndarray,
    latent_dim: int = 32,
    quick_mode: bool = True,
    seed: int = 42,
    lr: float = 1e-3,
    beta: float = 0.1,
) -> Dict:
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_tensor = torch.tensor(x_matrix, dtype=torch.float32)

    model = TabularVAE(input_dim=x_matrix.shape[1], latent_dim=latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    epochs = 20 if quick_mode else 80
    batch_size = min(128, len(x_tensor))
    history = []

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(x_tensor))
        epoch_loss = 0.0

        for i in range(0, len(x_tensor), batch_size):
            idx = perm[i : i + batch_size]
            xb = x_tensor[idx].to(device)

            optimizer.zero_grad()
            recon, mu, logvar, _ = model(xb)
            loss, recon_loss, kl_loss = vae_loss(recon, xb, mu, logvar, beta=beta)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())

        history.append({"total_loss": epoch_loss, "recon_loss": float(recon_loss.item()), "kl_loss": float(kl_loss.item())})

    model.eval()
    with torch.no_grad():
        mu, _ = model.encode(x_tensor.to(device))
        latent_z = mu.cpu().numpy()

    return {
        "model": model,
        "latent_z": latent_z,
        "history": history,
        "input_dim": x_matrix.shape[1],
        "latent_dim": latent_dim,
    }


def _coerce_binary(series: pd.Series) -> pd.Series:
    return _coerce_binary_with_aliases(series=series)


def _normalize_status_text(value: object) -> str:
    text = str(value).strip().lower()
    # Normalize separators/casing so values like "non-invasive", "non_invasive", "NON INVASIVE" align.
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _coerce_binary_with_aliases(
    series: pd.Series,
    positive_aliases: set[str] | None = None,
    negative_aliases: set[str] | None = None,
    positive_keywords: set[str] | None = None,
    negative_keywords: set[str] | None = None,
) -> pd.Series:
    base_positive = {"yes", "y", "true", "1", "on", "enabled", "present"}
    base_negative = {"no", "n", "false", "0", "off", "none", "unknown", "na", "n a"}

    positive_aliases = set() if positive_aliases is None else set(positive_aliases)
    negative_aliases = set() if negative_aliases is None else set(negative_aliases)
    positive_keywords = set() if positive_keywords is None else set(positive_keywords)
    negative_keywords = set() if negative_keywords is None else set(negative_keywords)

    positive_exact = base_positive | positive_aliases
    negative_exact = base_negative | negative_aliases

    normalized = series.apply(_normalize_status_text)

    values = pd.Series(np.nan, index=series.index, dtype="float")
    values = values.where(~normalized.isin(positive_exact), 1.0)
    values = values.where(~normalized.isin(negative_exact), 0.0)

    if negative_keywords:
        has_negative_kw = normalized.apply(lambda txt: any(kw in txt for kw in negative_keywords))
        values = values.where(~has_negative_kw, 0.0)

    if positive_keywords:
        has_positive_kw = normalized.apply(lambda txt: any(kw in txt for kw in positive_keywords))
        values = values.where(~has_positive_kw, 1.0)

    numeric = pd.to_numeric(series, errors="coerce")
    numeric_binary = (numeric > 0).astype(float)
    values = values.where(values.notna(), numeric_binary)
    return values.fillna(0).astype(int)


def build_discrete_actions(df: pd.DataFrame) -> np.ndarray:
    vent = (
        _coerce_binary_with_aliases(
            series=df["ventilation_status"],
            positive_aliases={
                "vent",
                "ventilated",
                "ventilator",
                "mechanical ventilation",
                "mechanical vent",
                "mech vent",
                "intubated",
                "invasive",
                "invasive ventilation",
                "non invasive",
                "noninvasive",
                "non invasive ventilation",
                "niv",
                "cpap",
                "bipap",
                "ett",
            },
            negative_aliases={
                "room air",
                "spontaneous",
                "extubated",
                "self ventilating",
                "no ventilation",
                "without ventilation",
                "not intubated",
            },
            positive_keywords={"vent", "intubat", "invasive", "cpap", "bipap", "niv", "ett"},
            negative_keywords={"room air", "extubat", "no vent", "without vent", "not intubat"},
        )
        if "ventilation_status" in df.columns
        else pd.Series(np.zeros(len(df), dtype=int))
    )
    vaso = _coerce_binary(df["vasopressor"]) if "vasopressor" in df.columns else pd.Series(np.zeros(len(df), dtype=int))
    return (vent.values + 2 * vaso.values).astype(np.int64)


def build_temporal_training_samples(
    latent_z: np.ndarray,
    df: pd.DataFrame,
    sequence_length: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    work = df.copy().reset_index(drop=True)
    work["_action_id"] = build_discrete_actions(work)

    if "patient_id" not in work.columns:
        work["patient_id"] = np.arange(len(work)) // max(6, sequence_length + 1)
    if "hour_bin" not in work.columns:
        if "icu_stay_hours" in work.columns:
            work["hour_bin"] = pd.to_numeric(work["icu_stay_hours"], errors="coerce").fillna(0)
        else:
            work["hour_bin"] = work.groupby("patient_id").cumcount()

    x_seq: List[np.ndarray] = []
    y_next: List[np.ndarray] = []

    for _, grp in work.sort_values(["patient_id", "hour_bin"]).groupby("patient_id"):
        idx = grp.index.values
        if len(idx) <= sequence_length:
            continue

        z_grp = latent_z[idx]
        a_grp = grp["_action_id"].values.astype(np.float32)

        for t in range(sequence_length, len(idx)):
            z_slice = z_grp[t - sequence_length : t]
            a_slice = a_grp[t - sequence_length : t].reshape(-1, 1)
            x_seq.append(np.concatenate([z_slice, a_slice], axis=1))
            y_next.append(z_grp[t])

    if not x_seq:
        raise ValueError("Not enough temporal information to build sequence samples.")

    return np.asarray(x_seq, dtype=np.float32), np.asarray(y_next, dtype=np.float32)


class TemporalProgressionLSTM(nn.Module):
    def __init__(self, latent_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=latent_dim + 1, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(x_seq)
        return self.head(h[:, -1, :])


def train_temporal_progression_model(
    x_seq: np.ndarray,
    y_next: np.ndarray,
    latent_dim: int,
    quick_mode: bool = True,
    seed: int = 42,
) -> Dict:
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = TemporalProgressionLSTM(latent_dim=latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    x_tensor = torch.tensor(x_seq, dtype=torch.float32).to(device)
    y_tensor = torch.tensor(y_next, dtype=torch.float32).to(device)

    epochs = 15 if quick_mode else 50
    batch_size = min(128, len(x_tensor))
    history = []

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(x_tensor))
        epoch_loss = 0.0

        for i in range(0, len(x_tensor), batch_size):
            idx = perm[i : i + batch_size]
            xb = x_tensor[idx]
            yb = y_tensor[idx]

            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())

        history.append(epoch_loss)

    return {
        "model": model,
        "history": history,
        "final_mse": float(history[-1]) if history else None,
    }


def predict_next_latent(
    temporal_model: TemporalProgressionLSTM,
    current_z: np.ndarray,
    action_ids: np.ndarray,
) -> np.ndarray:
    temporal_model.eval()
    device = next(temporal_model.parameters()).device
    seq = np.concatenate([current_z[:, None, :], action_ids[:, None, None].astype(np.float32)], axis=2)
    with torch.no_grad():
        pred = temporal_model(torch.tensor(seq, dtype=torch.float32).to(device))
    return pred.cpu().numpy()


@dataclass
class TreatmentEffectTLearner:
    propensity_model: LogisticRegression
    treated_model: LogisticRegression
    control_model: LogisticRegression

    def fit(self, x: np.ndarray, treatment: np.ndarray, outcome: np.ndarray) -> None:
        treatment = treatment.astype(int)
        self.propensity_model.fit(x, treatment)

        x_t = x[treatment == 1]
        y_t = outcome[treatment == 1]
        x_c = x[treatment == 0]
        y_c = outcome[treatment == 0]

        self.treated_model.fit(x_t, y_t)
        self.control_model.fit(x_c, y_c)

    def predict_outcome(self, x: np.ndarray, treatment_value: int) -> np.ndarray:
        if treatment_value == 1:
            return self.treated_model.predict_proba(x)[:, 1]
        return self.control_model.predict_proba(x)[:, 1]

    def predict_uplift(self, x: np.ndarray) -> np.ndarray:
        p_treated = self.predict_outcome(x, treatment_value=1)
        p_control = self.predict_outcome(x, treatment_value=0)
        return p_control - p_treated

    def ate_ipw(self, x: np.ndarray, treatment: np.ndarray, outcome: np.ndarray) -> float:
        prop = np.clip(self.propensity_model.predict_proba(x)[:, 1], 1e-3, 1 - 1e-3)
        w_t = treatment / prop
        w_c = (1 - treatment) / (1 - prop)
        ate = np.mean(w_t * outcome - w_c * outcome)
        return float(ate)


def fit_treatment_effect_model(x: np.ndarray, treatment: np.ndarray, outcome: np.ndarray) -> Dict:
    learner = TreatmentEffectTLearner(
        propensity_model=LogisticRegression(max_iter=400),
        treated_model=LogisticRegression(max_iter=400),
        control_model=LogisticRegression(max_iter=400),
    )
    learner.fit(x, treatment, outcome)
    uplift = learner.predict_uplift(x)

    uplift_surrogate = Ridge(alpha=1.0)
    uplift_surrogate.fit(x, uplift)

    return {
        "model": learner,
        "uplift": uplift,
        "ate_ipw": learner.ate_ipw(x, treatment, outcome),
        "uplift_surrogate": uplift_surrogate,
    }


@dataclass
class OutcomeRiskEstimator:
    model: LogisticRegression

    def fit(self, latent_z: np.ndarray, action_ids: np.ndarray, y: np.ndarray) -> None:
        features = np.concatenate([latent_z, action_ids.reshape(-1, 1)], axis=1)
        self.model.fit(features, y)

    def predict_risk(self, latent_z: np.ndarray, action_ids: np.ndarray) -> np.ndarray:
        features = np.concatenate([latent_z, action_ids.reshape(-1, 1)], axis=1)
        return self.model.predict_proba(features)[:, 1]

    def predict_survival(self, latent_z: np.ndarray, action_ids: np.ndarray) -> np.ndarray:
        return 1.0 - self.predict_risk(latent_z, action_ids)


class QNetwork(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 96) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _state_action_features(states: np.ndarray, actions: np.ndarray, action_scale: float) -> np.ndarray:
    action_feature = (actions.astype(np.float32) / max(action_scale, 1.0)).reshape(-1, 1)
    return np.concatenate([states, action_feature], axis=1).astype(np.float32)


def train_fitted_q_iteration(
    latent_z: np.ndarray,
    temporal_model: TemporalProgressionLSTM,
    uplift_surrogate: Ridge,
    action_space: List[int],
    quick_mode: bool = True,
    seed: int = 42,
) -> Dict:
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    action_scale = float(max(action_space)) if action_space else 1.0
    q_model = QNetwork(input_dim=latent_z.shape[1] + 1).to(device)
    optimizer = optim.Adam(q_model.parameters(), lr=1e-3)
    mse = nn.MSELoss()

    gamma = 0.95
    iterations = 10 if quick_mode else 30
    batch_size = min(256, len(latent_z) * len(action_space))
    history = []

    base_states = latent_z.astype(np.float32)

    for _ in range(iterations):
        all_states = []
        all_actions = []
        all_targets = []

        for action in action_space:
            action_vec = np.full(len(base_states), action, dtype=np.int64)
            next_states = predict_next_latent(temporal_model, base_states, action_vec)

            uplift = uplift_surrogate.predict(base_states)
            treat_bit = ((action_vec % 2) > 0).astype(np.float32)
            intensity_penalty = 0.02 * action_vec.astype(np.float32)
            reward = (2.0 * treat_bit - 1.0) * uplift - intensity_penalty

            future_q = []
            for next_action in action_space:
                next_feat = _state_action_features(
                    next_states,
                    np.full(len(next_states), next_action, dtype=np.int64),
                    action_scale,
                )
                with torch.no_grad():
                    q_vals = q_model(torch.tensor(next_feat, dtype=torch.float32).to(device)).cpu().numpy().reshape(-1)
                future_q.append(q_vals)

            max_future_q = np.max(np.vstack(future_q), axis=0)
            target = reward + gamma * max_future_q

            all_states.append(base_states)
            all_actions.append(action_vec)
            all_targets.append(target)

        train_states = np.concatenate(all_states, axis=0)
        train_actions = np.concatenate(all_actions, axis=0)
        train_targets = np.concatenate(all_targets, axis=0).astype(np.float32)

        features = _state_action_features(train_states, train_actions, action_scale)
        x_tensor = torch.tensor(features, dtype=torch.float32).to(device)
        y_tensor = torch.tensor(train_targets, dtype=torch.float32).reshape(-1, 1).to(device)

        perm = torch.randperm(len(x_tensor))
        epoch_loss = 0.0
        for i in range(0, len(x_tensor), batch_size):
            idx = perm[i : i + batch_size]
            xb = x_tensor[idx]
            yb = y_tensor[idx]

            optimizer.zero_grad()
            pred = q_model(xb)
            loss = mse(pred, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())

        history.append(epoch_loss)

    return {
        "model": q_model,
        "history": history,
        "action_space": action_space,
        "action_scale": action_scale,
    }


def recommend_actions(
    q_model: QNetwork,
    latent_z: np.ndarray,
    action_space: List[int],
    action_scale: float,
) -> np.ndarray:
    device = next(q_model.parameters()).device
    q_model.eval()
    scores = []
    with torch.no_grad():
        for action in action_space:
            feat = _state_action_features(latent_z, np.full(len(latent_z), action), action_scale)
            q = q_model(torch.tensor(feat, dtype=torch.float32).to(device)).cpu().numpy().reshape(-1)
            scores.append(q)

    stacked = np.vstack(scores).T
    best_idx = np.argmax(stacked, axis=1)
    return np.array([action_space[i] for i in best_idx], dtype=np.int64)
