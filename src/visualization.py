from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid")


def plot_target_distribution(df: pd.DataFrame, target_col: str = "adverse_outcome"):
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x=target_col)
    plt.title("Target Distribution")
    plt.tight_layout()
    plt.show()


def plot_numeric_boxplot(df: pd.DataFrame, x_col: str, y_col: str):
    plt.figure(figsize=(7, 4))
    sns.boxplot(data=df, x=x_col, y=y_col)
    plt.title(f"{y_col} by {x_col}")
    plt.tight_layout()
    plt.show()


def load_literature_table(csv_path: str) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def plot_literature_outcome_counts(literature_df: pd.DataFrame):
    if literature_df.empty or "primary_outcome" not in literature_df.columns:
        print("Literature table is empty or missing 'primary_outcome' column.")
        return

    plt.figure(figsize=(9, 4))
    ax = sns.countplot(
        data=literature_df,
        x="primary_outcome",
        order=literature_df["primary_outcome"].value_counts().index,
    )
    ax.tick_params(axis="x", labelrotation=35)
    plt.title("Literature Survey: Primary Outcome Frequency")
    plt.tight_layout()
    plt.show()


def _save_current_figure(save_path: Optional[Path]) -> Optional[str]:
    if save_path is None:
        return None
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return str(save_path)


def _print_skip(message: str):
    print(f"[literature-plots] Skipped: {message}")


def _numeric_series(df: pd.DataFrame, column: str) -> Optional[pd.Series]:
    if column not in df.columns:
        return None
    series = pd.to_numeric(df[column], errors="coerce").dropna()
    return series if not series.empty else None


def _has_columns(df: pd.DataFrame, required: List[str]) -> bool:
    return all(col in df.columns for col in required)


def plot_literature_boxplot(
    literature_df: pd.DataFrame,
    value_col: str = "metric_value",
    category_col: str = "model_family",
    max_categories: int = 12,
    save_path: Optional[Path] = None,
) -> Optional[str]:
    if literature_df.empty:
        _print_skip("box plot requires non-empty literature dataframe")
        return None
    if not _has_columns(literature_df, [value_col, category_col]):
        _print_skip(f"box plot requires columns: {value_col}, {category_col}")
        return None

    plot_df = literature_df[[value_col, category_col]].copy()
    plot_df[value_col] = pd.to_numeric(plot_df[value_col], errors="coerce")
    plot_df = plot_df.dropna(subset=[value_col, category_col])
    if len(plot_df) < 4:
        _print_skip("box plot requires at least 4 valid rows")
        return None

    keep_categories = plot_df[category_col].value_counts().head(max_categories).index
    plot_df = plot_df[plot_df[category_col].isin(keep_categories)]

    plt.figure(figsize=(10, 5))
    sns.boxplot(data=plot_df, x=category_col, y=value_col)
    plt.xticks(rotation=30, ha="right")
    plt.title(f"Literature Metric Distribution by {category_col.replace('_', ' ').title()}")
    plt.tight_layout()
    path = _save_current_figure(save_path)
    plt.show()
    return path


def plot_literature_violin(
    literature_df: pd.DataFrame,
    value_col: str = "metric_value",
    category_col: str = "model_family",
    max_categories: int = 10,
    save_path: Optional[Path] = None,
) -> Optional[str]:
    if literature_df.empty or not _has_columns(literature_df, [value_col, category_col]):
        _print_skip(f"violin plot requires columns: {value_col}, {category_col}")
        return None

    plot_df = literature_df[[value_col, category_col]].copy()
    plot_df[value_col] = pd.to_numeric(plot_df[value_col], errors="coerce")
    plot_df = plot_df.dropna(subset=[value_col, category_col])
    if len(plot_df) < 6:
        _print_skip("violin plot requires at least 6 valid rows")
        return None

    keep_categories = plot_df[category_col].value_counts().head(max_categories).index
    plot_df = plot_df[plot_df[category_col].isin(keep_categories)]

    plt.figure(figsize=(10, 5))
    sns.violinplot(data=plot_df, x=category_col, y=value_col, inner="quartile", cut=0)
    plt.xticks(rotation=30, ha="right")
    plt.title(f"Literature Violin Plot: {value_col.replace('_', ' ').title()}")
    plt.tight_layout()
    path = _save_current_figure(save_path)
    plt.show()
    return path


def plot_literature_distribution(
    literature_df: pd.DataFrame,
    value_col: str = "metric_value",
    bins: int = 15,
    save_path: Optional[Path] = None,
) -> Optional[str]:
    if literature_df.empty:
        _print_skip("distribution plot requires non-empty literature dataframe")
        return None

    values = _numeric_series(literature_df, value_col)
    if values is None or len(values) < 5:
        _print_skip(f"distribution plot requires at least 5 numeric values in {value_col}")
        return None

    plt.figure(figsize=(8, 4.5))
    sns.histplot(values, bins=bins, kde=True)
    plt.title(f"Literature Distribution: {value_col.replace('_', ' ').title()}")
    plt.xlabel(value_col.replace("_", " ").title())
    plt.tight_layout()
    path = _save_current_figure(save_path)
    plt.show()
    return path


def plot_model_family_counts(
    literature_df: pd.DataFrame,
    model_family_col: str = "model_family",
    max_categories: int = 15,
    save_path: Optional[Path] = None,
) -> Optional[str]:
    if literature_df.empty or model_family_col not in literature_df.columns:
        _print_skip(f"model family count plot requires {model_family_col}")
        return None

    counts = (
        literature_df[model_family_col]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
        .replace("", "Unknown")
        .value_counts()
        .head(max_categories)
    )
    if counts.empty:
        _print_skip("model family count plot has no categories to display")
        return None

    plt.figure(figsize=(10, 5))
    sns.barplot(x=counts.index, y=counts.values)
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Study Count")
    plt.title("Literature Survey: Model Family Counts")
    plt.tight_layout()
    path = _save_current_figure(save_path)
    plt.show()
    return path


def plot_method_outcome_heatmap(
    literature_df: pd.DataFrame,
    method_col: str = "model_family",
    outcome_col: str = "primary_outcome",
    save_path: Optional[Path] = None,
) -> Optional[str]:
    if literature_df.empty or not _has_columns(literature_df, [method_col, outcome_col]):
        _print_skip(f"heatmap requires columns: {method_col}, {outcome_col}")
        return None

    heat_df = literature_df[[method_col, outcome_col]].dropna()
    if len(heat_df) < 4:
        _print_skip("heatmap requires at least 4 rows with method and outcome")
        return None

    pivot = pd.crosstab(heat_df[method_col], heat_df[outcome_col])
    if pivot.empty:
        _print_skip("heatmap crosstab is empty")
        return None

    plt.figure(figsize=(10, 6))
    sns.heatmap(pivot, annot=True, fmt="d", cmap="YlGnBu")
    plt.title("Method vs Outcome Frequency Heatmap")
    plt.xlabel(outcome_col.replace("_", " ").title())
    plt.ylabel(method_col.replace("_", " ").title())
    plt.tight_layout()
    path = _save_current_figure(save_path)
    plt.show()
    return path


def plot_literature_pairplot(
    literature_df: pd.DataFrame,
    numeric_cols: Optional[List[str]] = None,
    hue_col: Optional[str] = "model_family",
    max_rows: int = 300,
    max_cols: int = 5,
    save_path: Optional[Path] = None,
) -> Optional[str]:
    if literature_df.empty:
        _print_skip("pairplot requires non-empty literature dataframe")
        return None

    if numeric_cols is None:
        inferred = []
        for col in ["year", "cohort_size", "metric_value", "effect_size", "ci_lower", "ci_upper"]:
            if col in literature_df.columns:
                inferred.append(col)
        numeric_cols = inferred

    valid_cols = []
    for col in numeric_cols:
        values = _numeric_series(literature_df, col)
        if values is not None and values.nunique() > 1:
            valid_cols.append(col)

    valid_cols = valid_cols[:max_cols]
    if len(valid_cols) < 2:
        _print_skip("pairplot requires at least 2 numeric columns with variability")
        return None

    plot_df = literature_df.copy()
    for col in valid_cols:
        plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")
    plot_df = plot_df.dropna(subset=valid_cols)
    if len(plot_df) < 5:
        _print_skip("pairplot requires at least 5 complete rows")
        return None

    if len(plot_df) > max_rows:
        plot_df = plot_df.sample(max_rows, random_state=42)

    pair_hue = hue_col if hue_col and hue_col in plot_df.columns else None
    grid = sns.pairplot(plot_df, vars=valid_cols, hue=pair_hue, diag_kind="hist")
    grid.fig.suptitle("Literature Pairplot", y=1.02)
    grid.fig.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        grid.fig.savefig(save_path, dpi=150, bbox_inches="tight")
        saved = str(save_path)
    else:
        saved = None
    plt.show()
    return saved


def plot_publication_trend(
    literature_df: pd.DataFrame,
    year_col: str = "year",
    save_path: Optional[Path] = None,
) -> Optional[str]:
    if literature_df.empty or year_col not in literature_df.columns:
        _print_skip(f"publication trend requires {year_col}")
        return None

    years = pd.to_numeric(literature_df[year_col], errors="coerce").dropna().astype(int)
    if years.empty:
        _print_skip("publication trend has no numeric year values")
        return None

    trend = years.value_counts().sort_index()
    if len(trend) < 2:
        _print_skip("publication trend requires at least 2 distinct years")
        return None

    plt.figure(figsize=(8, 4.5))
    sns.lineplot(x=trend.index, y=trend.values, marker="o")
    sns.barplot(x=trend.index, y=trend.values, alpha=0.35, color="#7aa6c2")
    plt.xlabel("Publication Year")
    plt.ylabel("Study Count")
    plt.title("Publication Trend Over Time")
    plt.tight_layout()
    path = _save_current_figure(save_path)
    plt.show()
    return path


def plot_effect_size_forest(
    literature_df: pd.DataFrame,
    effect_col: str = "effect_size",
    lower_col: str = "ci_lower",
    upper_col: str = "ci_upper",
    label_col: str = "paper_id",
    save_path: Optional[Path] = None,
) -> Optional[str]:
    required = [effect_col, lower_col, upper_col]
    if literature_df.empty or not _has_columns(literature_df, required):
        _print_skip(
            f"forest plot requires columns: {effect_col}, {lower_col}, {upper_col}"
        )
        return None

    plot_df = literature_df.copy()
    for col in required:
        plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")
    if label_col not in plot_df.columns:
        plot_df[label_col] = [f"study_{i + 1}" for i in range(len(plot_df))]
    plot_df = plot_df.dropna(subset=required)
    if len(plot_df) < 3:
        _print_skip("forest plot requires at least 3 rows with effect size and CIs")
        return None

    plot_df = plot_df.sort_values(effect_col).tail(25)
    y_positions = np.arange(len(plot_df))

    plt.figure(figsize=(9, max(5, len(plot_df) * 0.35)))
    plt.hlines(y=y_positions, xmin=plot_df[lower_col], xmax=plot_df[upper_col], color="gray")
    plt.scatter(plot_df[effect_col], y_positions, color="#1f77b4", zorder=3)
    plt.axvline(0.0, color="red", linestyle="--", linewidth=1)
    plt.yticks(y_positions, plot_df[label_col].astype(str))
    plt.xlabel("Effect Size")
    plt.title("Forest-Style Effect Size Plot")
    plt.tight_layout()
    path = _save_current_figure(save_path)
    plt.show()
    return path


def generate_literature_plot_suite(
    literature_df: pd.DataFrame,
    output_dir: str,
    quick_mode: bool = True,
) -> Dict[str, Optional[str]]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if literature_df.empty:
        _print_skip("plot suite received empty literature dataframe")
        return {}

    results = {
        "box_plot": plot_literature_boxplot(
            literature_df,
            save_path=output_path / "box_metric_by_model_family.png",
        ),
        "violin_plot": plot_literature_violin(
            literature_df,
            save_path=output_path / "violin_metric_by_model_family.png",
        ),
        "distribution_plot": plot_literature_distribution(
            literature_df,
            save_path=output_path / "distribution_metric_value.png",
        ),
        "model_family_counts": plot_model_family_counts(
            literature_df,
            save_path=output_path / "model_family_counts.png",
        ),
        "method_outcome_heatmap": plot_method_outcome_heatmap(
            literature_df,
            save_path=output_path / "method_vs_outcome_heatmap.png",
        ),
        "publication_trend": plot_publication_trend(
            literature_df,
            save_path=output_path / "publication_trend.png",
        ),
        "effect_size_forest": plot_effect_size_forest(
            literature_df,
            save_path=output_path / "effect_size_forest.png",
        ),
    }

    pairplot_rows = 140 if quick_mode else 300
    results["pairplot"] = plot_literature_pairplot(
        literature_df,
        max_rows=pairplot_rows,
        save_path=output_path / "pairplot_numeric_matrix.png",
    )

    created = sum(path is not None for path in results.values())
    print(f"[literature-plots] Created {created} plot(s) in {output_path}")
    return results
