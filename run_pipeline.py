"""Run the complete synthetic motor insurance pricing workflow."""

from pathlib import Path

from src.generate_data import save_portfolio
from src.modeling import clean_data, fit_and_evaluate


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "motor_insurance_synthetic.csv"
OUTPUT_DIR = ROOT / "outputs"


def main() -> None:
    raw = save_portfolio(DATA_PATH, n_policies=12_000, seed=42)
    clean = clean_data(raw)
    results = fit_and_evaluate(clean, OUTPUT_DIR)
    print(f"Pipeline complete: {results['rows']:,} clean policies")
    print(results["metrics"].round(4).to_string(index=False))
    print(f"\nArtifacts saved under: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
