# Digital Twin for Personalized ICU Treatment Optimization

Notebook-first scaffold for ICU modeling experiments with secure Kaggle credential usage and synthetic fallback data.

## Project Structure

- `notebooks/icu_digital_twin_kaggle.ipynb`: Main orchestration notebook.
- `src/`: Reusable Python modules for preprocessing, features, modeling, evaluation, and visualization.
- `data/literature/literature_summary_template.csv`: Starter table for literature survey plotting.
- `src/config.yaml`: Central project settings.

## Quick Start

1. Create environment and install dependencies:
   - `pip install -r requirements.txt`
2. Open and run `notebooks/icu_digital_twin_kaggle.ipynb`.
3. Keep `quick_mode` enabled in `src/config.yaml` for fast iteration.

## Run Modes

Set run mode in `src/config.yaml` under `data.ingestion.mode`:

- `demo` (default): always uses synthetic ICU data for safe, fast notebook runs.
- `real_data`: attempts real ingestion path first (local prepared CSV, local raw CSV, optional Kaggle pull), then uses synthetic fallback only if real data is unavailable.

The notebook writes an explicit readiness status artifact:

- `artifacts/run_readiness_status.json`

with keys:

- `run_mode_requested`
- `data_source_used`
- `real_data_validation_passed`
- `next_actions`

## Secure Kaggle Credentials (No Hardcoding)

Use one of these secure patterns:

1. Kaggle Notebook Secrets (recommended on Kaggle):
   - Store `KAGGLE_USERNAME` and `KAGGLE_KEY` in Kaggle Secrets.
   - Notebook reads them from environment variables at runtime.

2. Local environment variables:
   - Set `KAGGLE_USERNAME` and `KAGGLE_KEY` in your shell/profile.

3. Local `~/.kaggle/kaggle.json`:
   - Keep file outside repo.
   - Never commit the token file.

The notebook includes credential checks but does not include any token values.

## Real-Data Mode with Kaggle Token

Use these steps when you want a token-enabled real-data attempt:

1. Configure credentials securely (one of):
   - Kaggle secrets (`KAGGLE_USERNAME`, `KAGGLE_KEY`) when running on Kaggle.
   - Local environment variables (`KAGGLE_USERNAME`, `KAGGLE_KEY`).
   - Local `~/.kaggle/kaggle.json` outside this repo.
2. In `src/config.yaml`, set:
   - `data.ingestion.mode: real_data`
   - `data.ingestion.allow_kaggle_pull: true`
   - `data.ingestion.kaggle_dataset: <owner/dataset>`
   - `data.ingestion.kaggle_filename: <csv_name>` (optional but recommended)
3. Run the notebook top-to-bottom.
4. Confirm the run mode status cell reports whether real data was actually used.
5. Inspect `artifacts/run_readiness_status.json`:
   - `real_data_validation_passed: true` means real data path worked and passed critical schema checks.
   - `false` means fallback was used; follow `next_actions` for remediation.

## Data Access Notes

- MIMIC datasets require approved credentialed access and are not freely downloadable without authorization.
- Ingestion resolution order for `real_data` mode is: prepared local CSV, raw local CSV, optional Kaggle CLI pull (if enabled and credentials are available), then synthetic fallback.
- Kaggle pull is optional and off by default (`data.ingestion.allow_kaggle_pull: false`) and uses existing environment credentials/CLI setup only.
- If critical schema columns are missing in quick mode, the notebook stops before fragile feature extraction.

## Literature Survey Plotting Suite

The notebook includes a seaborn/matplotlib literature-survey plotting suite that reads:

- `data/literature/literature_summary_template.csv`

and saves figures to:

- `artifacts/literature_plots/`

### Available Plot Types

- Box plot: metric distribution by model family (`metric_value` vs `model_family`)
- Violin plot: metric distribution by model family
- Histogram + KDE distribution: `metric_value`
- Model family count/bar plot
- Method-vs-outcome heatmap (`model_family` x `primary_outcome`)
- Pairplot/scatter matrix (numeric columns such as `year`, `cohort_size`, `metric_value`, `effect_size`)
- Publication trend over year (`year`)
- Optional forest-style effect-size plot (if `effect_size`, `ci_lower`, `ci_upper` are present)

The plotting functions include guards for missing columns, empty inputs, and very small sample sizes.
Missing requirements produce informative skip messages instead of hard crashes.

### Expected Literature CSV Columns

Core columns for most plots:

- `paper_id`
- `title`
- `year`
- `dataset`
- `cohort_size`
- `model_family`
- `primary_outcome`
- `reported_metric`
- `metric_value`

Recommended enrichment columns:

- `sub_method`
- `features_summary`
- `p_value`
- `notes`

Optional effect-size columns for forest-style plots:

- `effect_size`
- `ci_lower`
- `ci_upper`

## Implemented Five-Layer Workflow

The notebook now includes an executable, quick-mode friendly five-layer digital twin demonstration:

1. Layer 1 - Patient State Encoder (Tabular VAE)
   - Learns latent patient embeddings `z` from tabular snapshots.
   - Optimizes reconstruction loss + KL divergence.
   - Configurable latent size (default `32`) and quick training loop.

2. Layer 2 - Temporal Disease Progression (LSTM)
   - Builds sequential samples by `patient_id` and hourly ordering (with safe fallback when IDs are unavailable).
   - Predicts `z_{t+1}` from recent `(z_t, action_t)` windows.
   - Reports temporal prediction MSE/RMSE.

3. Layer 3 - Treatment Effect Model (Propensity + T-learner)
   - Uses a binary treatment proxy (`ventilation` yes/no) with case-insensitive normalization for common status strings
     (for example: `invasive`, `non_invasive`, `vent`, `ventilator`, `intubated`, with separator-insensitive matching).
   - Trains propensity and treated/control outcome models.
   - Produces individual uplift estimates and IPW ATE summary.

4. Layer 4 - RL Policy Optimization (Lightweight Fitted-Q)
   - Uses learned temporal dynamics to simulate transitions for a discrete treatment action space.
   - Trains a compact Q-network with fitted-Q iteration in quick mode.
   - Produces treatment recommendation actions for each latent state.

5. Layer 5 - Outcome Risk Estimator (Mortality Proxy)
   - Logistic risk model over latent state + action.
   - Outputs adverse outcome risk and survival probability estimates.

## Evaluation Metrics (Quick-Mode Friendly)

The notebook now reports a compact evaluation summary after both the five-layer pipeline and baseline model sections.

- Baseline classifier metrics:
   - Accuracy, precision, recall, F1.
   - AUROC (`roc_auc`) with safe fallback to `NaN` if labels are single-class.

- Digital twin policy metrics:
   - `auroc_adverse_outcome`: AUROC using predicted adverse outcome risk under recommended actions.
   - `c_index_proxy`: Harrell-style concordance proxy using `icu_stay_hours` as a time-to-event proxy when available.
   - `policy_value_survival`: direct predicted policy value as mean survival estimate, $\mathbb{E}[1 - \hat{p}(\text{adverse} \mid s, \pi(s))]$.
   - `off_policy_ips`: inverse propensity scoring estimate,
      $V_{IPS} = \frac{1}{n} \sum_i \frac{\mathbb{1}[a_i = \pi(s_i)]}{\hat{p}(a_i \mid s_i)} r_i$.
   - `off_policy_wis`: weighted IPS estimate,
      $V_{WIS} = \frac{\sum_i w_i r_i}{\sum_i w_i}$ with $w_i = \frac{\mathbb{1}[a_i = \pi(s_i)]}{\hat{p}(a_i \mid s_i)}$.
   - `off_policy_effective_sample_size`: $\frac{(\sum_i w_i)^2}{\sum_i w_i^2}$.

Edge-case behavior is explicit and robust for quick mode:
- Single-class outcomes -> AUROC becomes `NaN`.
- No comparable survival pairs -> proxy C-index becomes `NaN`.
- No policy/behavior overlap -> WIS becomes `NaN`.
- Tiny samples append stability notes in the evaluation report.

### Artifact Outputs

Notebook execution writes artifacts to `artifacts/`:

- `latent_embeddings.npy`
- `risk_scores.npy`
- `recommended_actions.npy`
- `layer1_vae_state_dict.pt`
- `layer2_lstm_state_dict.pt`
- `layer4_fqi_qnet_state_dict.pt`
- `layer3_layer5_sklearn.pkl`
- `digital_twin_summary.json`
- `evaluation_report.json`

### Clinical Safety Note

This project is a research and educational demonstration only.
It is not validated for clinical deployment or real-world bedside decision support.

## Next Extension Points

- Add sequence models (transformers/RNN) and treatment-policy modules.
- Expand evaluation to calibration and clinical utility metrics.
- Add unit tests for schema checks and feature contracts.
