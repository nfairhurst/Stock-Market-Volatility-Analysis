import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # Allow headless execution without a desktop GUI.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import OLSInfluence

Y = "avg_daily_price_range_pct"
VOLUME = "previous_year_avg_volume_millions"
W = 'C(weekday, Treatment(reference="Friday"))'
S = 'C(sector, Treatment(reference="Information Technology"))'


def fit(response: str, rhs: str, data: pd.DataFrame):
    return smf.ols(f"{response} ~ {rhs}", data=data).fit()


def nested_test(label: str, smaller, larger):
    f_value, p_value, df_difference = larger.compare_f_test(smaller)
    print(f"  {label:28}  F={f_value:10.4f}  p={p_value:11.5g}  df={int(df_difference)}")
    return f_value, p_value


def diagnostics(name: str, model):
    w, p_shapiro = stats.shapiro(model.resid)
    bp_stat, bp_p, _, _ = het_breuschpagan(
        model.resid,
        sm.add_constant(np.asarray(model.fittedvalues)),
        robust=False,
    )
    print(f"{name}: Shapiro W={w:.5f}, p={p_shapiro:.5g}; "
          f"Breusch–Pagan chi²={bp_stat:.4f}, p={bp_p:.5g}")


def boxcox_r_grid(model) -> float:
    response = np.array(model.model.endog, dtype=float, copy=True)
    if not np.isfinite(response).all() or (response <= 0).any():
        raise ValueError("Box-Cox requires a strictly positive finite response")
    log_response = np.log(response)
    log_response -= log_response.mean()
    projection_basis, _ = np.linalg.qr(model.model.exog, mode="reduced")

    candidates = np.linspace(-2.0, 2.0, 100)
    log_likelihoods = []
    for lam in candidates:
        transformed = (
            np.expm1(lam * log_response) / lam
            if abs(lam) > 1e-9 else log_response
        )
        residuals = transformed - projection_basis @ (projection_basis.T @ transformed)
        rss = float(residuals @ residuals)
        log_likelihoods.append(-len(response) / 2 * np.log(rss))
    return float(candidates[np.argmax(log_likelihoods)])


def save_diagnostic_plot(name: str, model, output: Path) -> None:
    residuals = np.asarray(model.resid, dtype=float)
    fitted = np.asarray(model.fittedvalues, dtype=float)
    influence = OLSInfluence(model)
    standardized = np.asarray(influence.resid_studentized_internal, dtype=float)
    leverage = np.asarray(influence.hat_matrix_diag, dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes[0, 0].scatter(fitted, residuals, s=10, alpha=.55)
    axes[0, 0].axhline(0, color="red", lw=1)
    axes[0, 0].set(title="Residuals vs Fitted", xlabel="Fitted", ylabel="Residual")

    (theoretical, ordered), (slope, intercept, _) = stats.probplot(
        standardized, dist="norm", fit=True
    )
    axes[0, 1].scatter(theoretical, ordered, s=10, alpha=.55)
    axes[0, 1].plot(theoretical, intercept + slope * theoretical, color="red", lw=1)
    axes[0, 1].set(title="Normal Q-Q", xlabel="Theoretical quantiles", ylabel="Standardized residual")

    axes[1, 0].scatter(fitted, np.sqrt(np.abs(standardized)), s=10, alpha=.55)
    axes[1, 0].set(title="Scale–Location", xlabel="Fitted", ylabel="√|Standardized residual|")

    axes[1, 1].scatter(leverage, standardized, s=10, alpha=.55)
    axes[1, 1].axhline(0, color="red", lw=1)
    axes[1, 1].set(title="Residuals vs Leverage", xlabel="Leverage", ylabel="Standardized residual")

    for ax in axes.flat:
        ax.grid(alpha=.18)
    fig.suptitle(f"Model diagnostics — {name}")
    fig.tight_layout()
    fig.savefig(output, dpi=140, bbox_inches="tight")
    plt.close(fig)


def analyze(input_file: Path, output_dir: Path, plots: bool = False) -> dict:
    df = pd.read_csv(input_file)
    required = ["year", "sector", "weekday", Y, VOLUME, "year_minus_2001"]
    missing = set(required) - set(df)
    if missing:
        raise ValueError(f"Missing columns in {input_file}: {sorted(missing)}")

    train = df.loc[df["year"].between(2001, 2024)].copy()
    test = df.loc[df["year"] == 2025].copy()
    if len(train) != 1320 or len(test) != 55:
        raise ValueError("Expected 1,320 training rows and 55 holdout rows; check the dataset")
    if (train[Y] <= 0).any() or train[required].isna().any().any():
        raise ValueError("Training data must contain only valid positive response values")
    train["inverse_range"] = 1 / train[Y]

    base_rhs = f"{W} * {S} + year_minus_2001 + {VOLUME}"
    additive_rhs = f"{W} + {S} + year_minus_2001 + {VOLUME}"
    extended_rhs = base_rhs + f" + {S}:year_minus_2001"

    models = {
        "Original": fit(Y, base_rhs, train),
        "Original + Sector x Year": fit(Y, extended_rhs, train),
        "Reciprocal": fit("inverse_range", base_rhs, train),
        "Reciprocal + Sector x Year": fit("inverse_range", extended_rhs, train),
    }

    print(f"Training rows: {len(train):,}; 2025 holdout rows: {len(test):,}")

    for name, response in [("Original", Y), ("Reciprocal", "inverse_range")]:
        model = models[name]
        additive = fit(response, additive_rhs, train)
        print(f"\n{name} — tests of the primary question")
        nested_test("Weekday x Sector", additive, model)
        nested_test(
            "Weekday (additive model)",
            fit(response, f"{S} + year_minus_2001 + {VOLUME}", train),
            additive,
        )
        nested_test(
            "Sector (additive model)",
            fit(response, f"{W} + year_minus_2001 + {VOLUME}", train),
            additive,
        )
        nested_test(
            "Year (additive model)",
            fit(response, f"{W} + {S} + {VOLUME}", train),
            additive,
        )
        nested_test(
            "Previous-year volume", 
            fit(response, f"{W} + {S} + year_minus_2001", train),
            additive,
        )
        nested_test("Sector x Year", model, models[name + " + Sector x Year"])

    print("\nResidual diagnostics (conventional OLS tests):")
    for name, model in models.items():
        diagnostics(name, model)

    lambda_original = boxcox_r_grid(models["Original"])
    lambda_expanded = boxcox_r_grid(models["Original + Sector x Year"])
    print(f"\nBox-Cox lambda, Original model: {lambda_original:.6f}")
    print(f"Box-Cox lambda, Sector x Year model: {lambda_expanded:.6f}")
    if abs(lambda_original + 1) > .2 or abs(lambda_expanded + 1) > .2:
        raise ValueError("Box-Cox does not support a reciprocal response for both models")

    predictions = test[["year", "sector", "weekday"]].copy()
    predictions["actual"] = test[Y].to_numpy()

    model_columns = [
        ("Original", "original"),
        ("Reciprocal", "reciprocal"),
        ("Original + Sector x Year", "sector_year"),
        ("Reciprocal + Sector x Year", "reciprocal_sector_year"),
    ]
    errors = []
    for name, column in model_columns:
        predicted = np.asarray(models[name].predict(test), dtype=float)
        if name.startswith("Reciprocal"):
            if not np.isfinite(predicted).all() or (predicted <= 0).any():
                raise ValueError(f"Reciprocal prediction for {name} was nonpositive")
            predicted = 1 / predicted
        predictions[column] = predicted
        rmse = np.sqrt(np.square(predictions["actual"].to_numpy() - predicted).mean())
        errors.append({"model": name, "rmse_2025": float(rmse)})

    results = pd.DataFrame(errors)
    print("\n2025 held-out RMSE (percentage points):")
    print(results.to_string(index=False, float_format=lambda n: f"{n:.6f}"))

    expanded = models["Original + Sector x Year"]
    baseline = float(expanded.params["year_minus_2001"])
    sectors = ["Information Technology"] + sorted(
        set(train["sector"]) - {"Information Technology"}
    )
    slopes = pd.DataFrame([
        {
            "sector": sector,
            "annual_change_pct_points": baseline + float(expanded.params.get(
                f"{S}[T.{sector}]:year_minus_2001", 0.0
            )),
        }
        for sector in sectors
    ])

    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "sp500_model_rmse_2025.csv", index=False)
    predictions.to_csv(output_dir / "sp500_predictions_2025.csv", index=False)
    slopes.to_csv(output_dir / "sp500_sector_year_slopes.csv", index=False)

    if plots:
        for name, model in models.items():
            slug = name.lower().replace(" ", "_").replace("+", "plus")
            save_diagnostic_plot(name, model, output_dir / f"diagnostics_{slug}.png")
        print(f"Saved four diagnostic figures to {output_dir.resolve()}")

    print(f"\nSaved CSV results to {output_dir.resolve()}")
    return {"models": models, "rmse": results, "predictions": predictions, "slopes": slopes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("sp500_working.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--plots", action="store_true", help="Save four diagnostic plot panels")
    args = parser.parse_args()
    analyze(args.input, args.output_dir, args.plots)


if __name__ == "__main__":
    main()
