"""Cleaning, actuarial modeling, evaluation, and reporting utilities."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import mean_absolute_error, mean_gamma_deviance, mean_poisson_deviance
from sklearn.model_selection import train_test_split


CATEGORIES = {
    "region": ["Other", "Ankara", "Istanbul", "Izmir"],
    "fuel_type": ["Petrol", "Diesel", "Hybrid"],
    "coverage": ["Third Party", "Comprehensive"],
}
FREQUENCY_FORMULA = (
    "claim_count ~ driver_age + I(driver_age ** 2) + vehicle_age + "
    "vehicle_power_hp + annual_mileage_km + prior_claims + "
    "C(region) + C(fuel_type) + C(coverage)"
)
SEVERITY_FORMULA = (
    "average_claim_amount ~ driver_age + I(driver_age ** 2) + vehicle_age + "
    "vehicle_power_hp + vehicle_value_try + prior_claims + "
    "C(region) + C(fuel_type) + C(coverage)"
)


def clean_data(raw: pd.DataFrame) -> pd.DataFrame:
    data = raw.drop_duplicates(subset="policy_id").copy()
    numeric = [
        "exposure", "driver_age", "vehicle_age", "vehicle_power_hp",
        "vehicle_value_try", "annual_mileage_km", "prior_claims",
        "claim_count", "total_claim_amount_try",
    ]
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="coerce")
    data = data.dropna(subset=numeric + list(CATEGORIES))
    valid = (
        data["exposure"].between(0.01, 1)
        & data["driver_age"].between(18, 100)
        & (data["claim_count"] >= 0)
        & (data["total_claim_amount_try"] >= 0)
        & ~((data["claim_count"] == 0) & (data["total_claim_amount_try"] > 0))
    )
    data = data.loc[valid].copy()
    for column, levels in CATEGORIES.items():
        data[column] = pd.Categorical(data[column], categories=levels)
    data["average_claim_amount"] = np.where(
        data["claim_count"] > 0,
        data["total_claim_amount_try"] / data["claim_count"],
        np.nan,
    )
    return data


def normalized_gini(actual: np.ndarray, predicted: np.ndarray) -> float:
    order = np.argsort(predicted)
    actual_sorted = np.asarray(actual)[order]
    if actual_sorted.sum() <= 0:
        return float("nan")
    lorenz = np.cumsum(actual_sorted) / actual_sorted.sum()
    gini = 1 - 2 * np.trapz(lorenz, dx=1 / len(lorenz))
    perfect_order = np.argsort(actual)
    perfect = np.cumsum(np.asarray(actual)[perfect_order]) / np.asarray(actual).sum()
    perfect_gini = 1 - 2 * np.trapz(perfect, dx=1 / len(perfect))
    return float(gini / perfect_gini) if perfect_gini else float("nan")


def fit_and_evaluate(data: pd.DataFrame, output_dir: Path) -> dict:
    train, test = train_test_split(data, test_size=0.25, random_state=42)
    offset_train = np.log(train["exposure"])
    offset_test = np.log(test["exposure"])

    poisson = smf.glm(
        FREQUENCY_FORMULA, data=train, offset=offset_train,
        family=sm.families.Poisson(),
    ).fit()
    dispersion = float(poisson.pearson_chi2 / poisson.df_resid)
    nb_alpha = max((dispersion - 1) / max(train["claim_count"].mean(), 0.01), 0.05)
    negative_binomial = smf.glm(
        FREQUENCY_FORMULA, data=train, offset=offset_train,
        family=sm.families.NegativeBinomial(alpha=nb_alpha),
    ).fit()

    severity_train = train.loc[train["claim_count"] > 0].copy()
    severity_test = test.loc[test["claim_count"] > 0].copy()
    gamma = smf.glm(
        SEVERITY_FORMULA,
        data=severity_train,
        family=sm.families.Gamma(link=sm.families.links.Log()),
        freq_weights=severity_train["claim_count"],
    ).fit()

    poisson_count = np.clip(poisson.predict(test, offset=offset_test), 1e-9, None)
    nb_count = np.clip(negative_binomial.predict(test, offset=offset_test), 1e-9, None)
    gamma_severity = np.clip(gamma.predict(test), 1e-9, None)
    predicted_pure_premium = nb_count / test["exposure"] * gamma_severity
    actual_pure_premium = test["total_claim_amount_try"] / test["exposure"]

    severity_pred_claimants = np.clip(gamma.predict(severity_test), 1e-9, None)
    metrics = pd.DataFrame([
        {"model": "Poisson frequency", "aic": poisson.aic,
         "test_deviance": mean_poisson_deviance(test["claim_count"], poisson_count),
         "test_mae": mean_absolute_error(test["claim_count"], poisson_count),
         "pearson_dispersion": dispersion},
        {"model": "Negative Binomial frequency", "aic": negative_binomial.aic,
         "test_deviance": mean_poisson_deviance(test["claim_count"], nb_count),
         "test_mae": mean_absolute_error(test["claim_count"], nb_count),
         "pearson_dispersion": np.nan},
        {"model": "Gamma severity", "aic": gamma.aic,
         "test_deviance": mean_gamma_deviance(
             severity_test["average_claim_amount"], severity_pred_claimants,
             sample_weight=severity_test["claim_count"]),
         "test_mae": mean_absolute_error(
             severity_test["average_claim_amount"], severity_pred_claimants,
             sample_weight=severity_test["claim_count"]),
         "pearson_dispersion": gamma.pearson_chi2 / gamma.df_resid},
        {"model": "Pure premium", "aic": np.nan, "test_deviance": np.nan,
         "test_mae": mean_absolute_error(actual_pure_premium, predicted_pure_premium),
         "pearson_dispersion": np.nan},
    ])
    metrics["normalized_gini"] = np.nan
    metrics.loc[metrics["model"] == "Pure premium", "normalized_gini"] = normalized_gini(
        actual_pure_premium.to_numpy(), predicted_pure_premium.to_numpy()
    )

    scored = test[["policy_id", "exposure", "claim_count", "total_claim_amount_try"]].copy()
    scored["predicted_annual_frequency"] = nb_count / test["exposure"]
    scored["predicted_severity_try"] = gamma_severity
    scored["predicted_pure_premium_try"] = predicted_pure_premium
    scored["actual_pure_premium_try"] = actual_pure_premium
    scored["risk_decile"] = pd.qcut(
        scored["predicted_pure_premium_try"], 10, labels=False, duplicates="drop"
    ) + 1
    calibration = scored.groupby("risk_decile", observed=True).agg(
        policies=("policy_id", "count"),
        exposure=("exposure", "sum"),
        predicted_pure_premium_try=("predicted_pure_premium_try", "mean"),
        actual_pure_premium_try=("actual_pure_premium_try", "mean"),
    ).reset_index()

    tables_dir = output_dir / "tables"
    charts_dir = output_dir / "charts"
    tables_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)
    metrics.round(4).to_csv(tables_dir / "model_metrics.csv", index=False)
    calibration.round(2).to_csv(tables_dir / "decile_calibration.csv", index=False)
    scored.round(2).to_csv(tables_dir / "sample_scored_policies.csv", index=False)

    with (output_dir / "model_summary.txt").open("w", encoding="utf-8") as handle:
        handle.write("POISSON FREQUENCY MODEL\n")
        handle.write(poisson.summary().as_text())
        handle.write("\n\nNEGATIVE BINOMIAL FREQUENCY MODEL\n")
        handle.write(negative_binomial.summary().as_text())
        handle.write(f"\n\nNB alpha used: {nb_alpha:.4f}\n")
        handle.write("\nGAMMA SEVERITY MODEL\n")
        handle.write(gamma.summary().as_text())

    _make_charts(data, calibration, scored, charts_dir)
    return {"metrics": metrics, "calibration": calibration, "rows": len(data)}


def _make_charts(data: pd.DataFrame, calibration: pd.DataFrame,
                 scored: pd.DataFrame, charts_dir: Path) -> None:
    sns.set_theme(style="whitegrid", context="talk")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.countplot(data=data, x="claim_count", color="#377eb8", ax=ax)
    ax.set(title="Claim count distribution", xlabel="Claims per policy", ylabel="Policies")
    ax.set_xlim(-0.5, min(data["claim_count"].max() + 0.5, 6.5))
    fig.tight_layout()
    fig.savefig(charts_dir / "claim_count_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(calibration["risk_decile"], calibration["actual_pure_premium_try"],
            marker="o", label="Actual")
    ax.plot(calibration["risk_decile"], calibration["predicted_pure_premium_try"],
            marker="o", label="Predicted")
    ax.set(title="Pure premium calibration by risk decile",
           xlabel="Predicted risk decile (low to high)", ylabel="TRY per policy-year")
    ax.legend()
    fig.tight_layout()
    fig.savefig(charts_dir / "pure_premium_calibration.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    plot_data = scored.sample(min(1_500, len(scored)), random_state=42)
    ax.scatter(plot_data["predicted_pure_premium_try"],
               plot_data["actual_pure_premium_try"], alpha=0.25, s=24)
    upper = np.percentile(plot_data["predicted_pure_premium_try"], 99)
    ax.set(xlim=(0, upper), title="Predicted vs actual pure premium",
           xlabel="Predicted (TRY)", ylabel="Actual (TRY)")
    fig.tight_layout()
    fig.savefig(charts_dir / "predicted_vs_actual.png", dpi=160)
    plt.close(fig)
