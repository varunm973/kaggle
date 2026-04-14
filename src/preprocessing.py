import pathlib
import os
import subprocess
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import yaml


def _normalize_run_mode(mode: str | None) -> str:
    value = (mode or "auto").strip().lower()
    if value in {"demo", "synthetic"}:
        return "demo"
    if value == "real_data":
        return "real_data"
    return "auto"


def load_config(config_path: str) -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def generate_synthetic_icu_data(n_samples: int = 500, random_seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)

    age = rng.integers(18, 90, n_samples)
    gender = rng.choice(["M", "F"], size=n_samples, p=[0.55, 0.45])
    heart_rate = rng.normal(88, 16, n_samples).clip(40, 180)
    mean_arterial_pressure = rng.normal(75, 12, n_samples).clip(40, 130)
    lactate = rng.gamma(shape=2.0, scale=1.2, size=n_samples).clip(0.2, 12)
    creatinine = rng.gamma(shape=2.0, scale=0.6, size=n_samples).clip(0.2, 8)
    sofa_score = rng.integers(0, 18, n_samples)
    ventilation_status = rng.choice(["none", "non_invasive", "invasive"], size=n_samples, p=[0.5, 0.25, 0.25])
    vasopressor = rng.choice(["no", "yes"], size=n_samples, p=[0.75, 0.25])
    icu_stay_hours = rng.integers(6, 240, n_samples)

    # Higher severity and organ dysfunction increase probability of adverse outcome.
    logit = (
        -4.5
        + 0.035 * age
        + 0.02 * (heart_rate - 80)
        - 0.025 * (mean_arterial_pressure - 70)
        + 0.55 * lactate
        + 0.3 * creatinine
        + 0.17 * sofa_score
        + 0.65 * (ventilation_status == "invasive")
        + 0.5 * (vasopressor == "yes")
    )
    prob = 1 / (1 + np.exp(-logit))
    adverse_outcome = rng.binomial(1, prob.clip(0.01, 0.99))

    return pd.DataFrame(
        {
            "age": age,
            "gender": gender,
            "heart_rate": heart_rate,
            "mean_arterial_pressure": mean_arterial_pressure,
            "lactate": lactate,
            "creatinine": creatinine,
            "sofa_score": sofa_score,
            "ventilation_status": ventilation_status,
            "vasopressor": vasopressor,
            "icu_stay_hours": icu_stay_hours,
            "adverse_outcome": adverse_outcome,
        }
    )


def clean_icu_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    numeric_cols = [
        "age",
        "heart_rate",
        "mean_arterial_pressure",
        "lactate",
        "creatinine",
        "sofa_score",
        "icu_stay_hours",
    ]
    for col in numeric_cols:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
            missing_mask = cleaned[col].isna()
            cleaned[f"{col}_was_missing"] = missing_mask.astype(int)

            median_value = cleaned[col].median()
            fill_value = 0.0 if pd.isna(median_value) else float(median_value)
            cleaned[col] = cleaned[col].fillna(fill_value)

    categorical_cols = ["gender", "ventilation_status", "vasopressor"]
    for col in categorical_cols:
        if col in cleaned.columns:
            normalized = cleaned[col].astype("string").str.strip()
            placeholder_missing = normalized.str.lower().isin({"", "nan", "none", "null", "<na>"})
            missing_mask = cleaned[col].isna() | placeholder_missing.fillna(False)

            cleaned[f"{col}_was_missing"] = missing_mask.astype(int)
            normalized = normalized.mask(missing_mask, "unknown")
            cleaned[col] = normalized.fillna("unknown").astype(str)

    if "adverse_outcome" in cleaned.columns:
        cleaned["adverse_outcome"] = pd.to_numeric(cleaned["adverse_outcome"], errors="coerce").fillna(0)
        cleaned["adverse_outcome"] = cleaned["adverse_outcome"].astype(int).clip(0, 1)

    return cleaned


def load_icu_data(config: Dict, quick_mode: bool = True) -> Tuple[pd.DataFrame, str]:
    paths_cfg = config.get("paths", {})
    prepared_path = pathlib.Path(paths_cfg.get("prepared_icu_csv", paths_cfg.get("raw_mimic_csv", "")))
    raw_path = pathlib.Path(paths_cfg.get("raw_mimic_csv", ""))

    ingestion_cfg = config.get("data", {}).get("ingestion", {})
    run_mode = _normalize_run_mode(ingestion_cfg.get("mode", "auto"))
    synthetic_cfg = config.get("data", {}).get("synthetic", {})

    if run_mode == "demo":
        if not synthetic_cfg.get("enabled", True):
            raise FileNotFoundError("Demo mode requires synthetic data, but synthetic fallback is disabled.")

        n_samples = min(300, synthetic_cfg["n_samples"]) if quick_mode else synthetic_cfg["n_samples"]
        df = generate_synthetic_icu_data(
            n_samples=n_samples,
            random_seed=config["project"]["random_seed"],
        )
        return df, "synthetic_demo_mode"

    if prepared_path and prepared_path.exists():
        df = pd.read_csv(prepared_path)
        source = f"local_prepared:{prepared_path}"
        return df, source

    if raw_path and raw_path.exists():
        df = pd.read_csv(raw_path)
        source = f"local_raw:{raw_path}"
        return df, source

    pulled_csv = None
    kaggle_attempted = bool(ingestion_cfg.get("allow_kaggle_pull", False)) and run_mode in {"auto", "real_data"}
    if kaggle_attempted:
        pulled_csv = _try_kaggle_pull(ingestion_cfg, paths_cfg)

    if pulled_csv is not None and pulled_csv.exists():
        df = pd.read_csv(pulled_csv)
        source = f"kaggle_pull:{pulled_csv}"
        return df, source

    if not synthetic_cfg.get("enabled", True):
        raise FileNotFoundError(
            "No local ICU data available, Kaggle pull unavailable, and synthetic fallback is disabled."
        )

    n_samples = min(300, synthetic_cfg["n_samples"]) if quick_mode else synthetic_cfg["n_samples"]
    df = generate_synthetic_icu_data(
        n_samples=n_samples,
        random_seed=config["project"]["random_seed"],
    )
    if run_mode == "real_data":
        source = "synthetic_fallback_real_data_mode"
    else:
        source = "synthetic_fallback" if not kaggle_attempted else "synthetic_fallback_after_kaggle_attempt"

    return df, source


def _try_kaggle_pull(ingestion_cfg: Dict, paths_cfg: Dict) -> pathlib.Path | None:
    dataset = ingestion_cfg.get("kaggle_dataset", "").strip()
    expected_file = ingestion_cfg.get("kaggle_filename", "").strip()
    download_dir = pathlib.Path(paths_cfg.get("kaggle_download_dir", "data/raw/kaggle"))
    has_env_credentials = bool(os.getenv("KAGGLE_USERNAME")) and bool(os.getenv("KAGGLE_KEY"))
    has_local_json = (pathlib.Path.home() / ".kaggle" / "kaggle.json").exists()

    if not dataset:
        print("[ingestion] Kaggle pull skipped: 'kaggle_dataset' not configured.")
        return None

    if not (has_env_credentials or has_local_json):
        print("[ingestion] Kaggle pull skipped: no Kaggle credentials detected in env or ~/.kaggle/kaggle.json.")
        return None

    download_dir.mkdir(parents=True, exist_ok=True)

    try:
        result = subprocess.run(
            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                dataset,
                "-p",
                str(download_dir),
                "--unzip",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        print("[ingestion] Kaggle pull skipped: kaggle CLI not installed.")
        return None

    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        print(f"[ingestion] Kaggle pull failed (non-fatal): {stderr[:200]}")
        return None

    if expected_file:
        candidate = download_dir / expected_file
        if candidate.exists():
            return candidate
        print(f"[ingestion] Kaggle pull succeeded, but expected file not found: {candidate}")
        return None

    csv_candidates = sorted(download_dir.glob("*.csv"))
    if not csv_candidates:
        print("[ingestion] Kaggle pull succeeded, but no CSV files were found.")
        return None

    return csv_candidates[0]
