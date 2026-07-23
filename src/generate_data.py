"""Generate a realistic, fully synthetic motor insurance portfolio."""

from pathlib import Path

import numpy as np
import pandas as pd


def generate_portfolio(n_policies: int = 12_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = np.clip(np.rint(rng.normal(43, 14, n_policies)), 18, 80).astype(int)
    vehicle_age = np.clip(rng.poisson(6, n_policies), 0, 20)
    vehicle_power = np.clip(np.rint(rng.normal(105, 30, n_policies)), 55, 240).astype(int)
    vehicle_value = np.clip(
        220_000 + vehicle_power * 4_200 - vehicle_age * 9_000
        + rng.normal(0, 90_000, n_policies),
        120_000,
        1_800_000,
    ).round(0)
    annual_mileage = np.clip(rng.normal(14_000, 5_000, n_policies), 2_000, 40_000).round(0)
    region = rng.choice(["Istanbul", "Ankara", "Izmir", "Other"], n_policies,
                        p=[0.34, 0.18, 0.15, 0.33])
    fuel_type = rng.choice(["Petrol", "Diesel", "Hybrid"], n_policies,
                           p=[0.48, 0.38, 0.14])
    coverage = rng.choice(["Third Party", "Comprehensive"], n_policies,
                          p=[0.42, 0.58])
    prior_claims = np.clip(rng.negative_binomial(1, 0.76, n_policies), 0, 4)
    exposure = rng.uniform(0.35, 1.0, n_policies).round(3)

    log_freq = (
        -2.35
        + 0.50 * (age < 25)
        + 0.18 * (age >= 65)
        + 0.0035 * (vehicle_power - 100)
        + 0.000025 * (annual_mileage - 14_000)
        + 0.25 * (region == "Istanbul")
        + 0.11 * (region == "Ankara")
        + 0.34 * prior_claims
        + 0.08 * (coverage == "Comprehensive")
    )
    mean_count = exposure * np.exp(log_freq)
    # Gamma-Poisson mixture creates realistic over-dispersion.
    latent_risk = rng.gamma(shape=1.6, scale=1 / 1.6, size=n_policies)
    claim_count = rng.poisson(mean_count * latent_risk)

    log_severity = (
        np.log(28_000)
        + 0.22 * (age < 25)
        + 0.0000010 * (vehicle_value - 400_000)
        + 0.14 * (vehicle_power > 140)
        + 0.22 * (coverage == "Comprehensive")
        + 0.10 * (region == "Istanbul")
    )
    expected_severity = np.exp(log_severity)
    total_claim_amount = np.zeros(n_policies)
    for idx in np.flatnonzero(claim_count):
        count = claim_count[idx]
        claims = rng.gamma(shape=2.2, scale=expected_severity[idx] / 2.2, size=count)
        total_claim_amount[idx] = claims.sum()

    return pd.DataFrame({
        "policy_id": [f"POL{i:06d}" for i in range(1, n_policies + 1)],
        "exposure": exposure,
        "driver_age": age,
        "vehicle_age": vehicle_age,
        "vehicle_power_hp": vehicle_power,
        "vehicle_value_try": vehicle_value.astype(int),
        "annual_mileage_km": annual_mileage.astype(int),
        "region": region,
        "fuel_type": fuel_type,
        "coverage": coverage,
        "prior_claims": prior_claims,
        "claim_count": claim_count,
        "total_claim_amount_try": total_claim_amount.round(2),
    })


def save_portfolio(path: Path, n_policies: int = 12_000, seed: int = 42) -> pd.DataFrame:
    data = generate_portfolio(n_policies=n_policies, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)
    return data
