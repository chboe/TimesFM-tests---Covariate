import datetime
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import timesfm
import jax
from typing import List, Dict, Any, Optional
import json
from dataclasses import dataclass, asdict
import itertools
import benchmark_config as cfg

# --------------------------------
# Data Classes
# --------------------------------
@dataclass
class BenchmarkConfig:
    context_hours: int
    covariates: List[str]
    prediction_date: str
    horizon_hours: int = cfg.HORIZON_HOURS
    
    def get_id(self) -> str:
        """Generate unique identifier for this configuration"""
        cov_str = "_".join(self.covariates) if self.covariates else "nocov"
        return f"ctx{self.context_hours}_date{self.prediction_date}_{cov_str}"
    
    def get_short_name(self) -> str:
        """Generate human-readable name"""
        cov_count = len(self.covariates)
        cov_str = f"{cov_count}cov" if cov_count > 0 else "nocov"
        return f"{self.context_hours}h_{cov_str}_{self.prediction_date}"

@dataclass
class ForecastMetrics:
    config_id: str
    context_hours: int
    covariates: List[str]
    prediction_date: str
    horizon_hours: int
    mae_sum: float
    mae_mean: float
    mae_by_hour: List[float]
    rmse_sum: float
    rmse_mean: float
    mape_mean: float
    forecast_values: List[float]
    actual_values: List[float]
    execution_time_seconds: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

# --------------------------------
# Helper Functions
# --------------------------------
def load_and_prepare_data(csv_path: str) -> tuple:
    """Load CSV and prepare time series data"""
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Create time index
    ts = pd.to_datetime(df[cfg.TS_COL], utc=True)
    
    # Create target series
    s = pd.Series(pd.to_numeric(df[cfg.VAL_COL], errors="coerce").values, index=ts).dropna()
    s = s.sort_index().asfreq("h")
    
    return df, s

def prepare_covariates(df: pd.DataFrame, covariates: List[str], ts: pd.DatetimeIndex) -> Optional[pd.DataFrame]:
    """Prepare covariate dataframe"""
    if not covariates:
        return None
    
    available_covs = [c for c in covariates if c in df.columns]
    missing_covs = [c for c in covariates if c not in df.columns]
    
    if missing_covs:
        print(f"  WARNING: Missing covariates: {missing_covs}")
    
    if not available_covs:
        print("  WARNING: No covariates available, skipping this config")
        return None
    
    cov_data = {}
    for col in available_covs:
        cov_data[col] = pd.to_numeric(df[col], errors="coerce").values
    
    cov_df = pd.DataFrame(cov_data, index=ts)
    cov_df = cov_df.sort_index()
    
    return cov_df

def calculate_metrics(forecast: np.ndarray, actual: np.ndarray) -> Dict[str, Any]:
    """Calculate various error metrics"""
    errors = np.abs(forecast - actual)
    squared_errors = (forecast - actual) ** 2
    
    # Avoid division by zero in MAPE
    actual_nonzero = actual.copy()
    actual_nonzero[actual_nonzero == 0] = 1e-10
    percentage_errors = np.abs((actual - forecast) / actual_nonzero) * 100
    
    return {
        "mae_sum": float(np.sum(errors)),
        "mae_mean": float(np.mean(errors)),
        "mae_by_hour": errors.tolist(),
        "rmse_sum": float(np.sqrt(np.sum(squared_errors))),
        "rmse_mean": float(np.sqrt(np.mean(squared_errors))),
        "mape_mean": float(np.mean(percentage_errors)),
    }

def run_single_forecast(config: BenchmarkConfig, s: pd.Series, df: pd.DataFrame, 
                       ts: pd.DatetimeIndex, model=None) -> tuple:
    """Run a single forecast with given configuration"""
    import time
    start_time = time.time()
    
    print(f"\n{'='*60}")
    print(f"Running: {config.get_short_name()}")
    print(f"{'='*60}")
    
    # Define time windows
    prediction_start_time = pd.Timestamp(config.prediction_date, tz=datetime.timezone.utc)
    prediction_end_time = prediction_start_time + pd.Timedelta(hours=config.horizon_hours - 1)
    context_start_time = prediction_start_time - pd.Timedelta(hours=config.context_hours)
    context_end_time = prediction_start_time - pd.Timedelta(hours=1)
    
    print(f"  Context: {context_start_time} to {context_end_time}")
    print(f"  Forecast: {prediction_start_time} to {prediction_end_time}")
    
    # Extract context window
    context_series = s.loc[context_start_time:context_end_time]
    if len(context_series) == 0:
        raise ValueError(f"No context data available for {config.prediction_date}")
    
    y = context_series.to_numpy()
    print(f"  Context length: {len(y)} hours")
    
    # Extract actual values for comparison
    actual_series = s.loc[prediction_start_time:prediction_end_time]
    if len(actual_series) < config.horizon_hours:
        raise ValueError(f"Insufficient actual data for evaluation (have {len(actual_series)}, need {config.horizon_hours})")
    
    actual_values = actual_series.to_numpy()[:config.horizon_hours]
    
    # Load model if not provided
    if model is None:
        print("  Loading TimesFM model...")
        model = timesfm.TimesFm(
            hparams=timesfm.TimesFmHparams(
                backend=cfg.MODEL_CONFIG["backend"],
                per_core_batch_size=cfg.MODEL_CONFIG["per_core_batch_size"],
                horizon_len=config.horizon_hours,
                context_len=min(len(y), config.context_hours),
                num_layers=cfg.MODEL_CONFIG["num_layers"],
                use_positional_embedding=cfg.MODEL_CONFIG["use_positional_embedding"],
            ),
            checkpoint=timesfm.TimesFmCheckpoint(
                huggingface_repo_id=cfg.MODEL_CONFIG["huggingface_repo_id"]
            ),
        )
    
    # Prepare covariates if needed
    if config.covariates:
        cov_df = prepare_covariates(df, config.covariates, ts)
        if cov_df is None:
            raise ValueError("Failed to prepare covariates")
        
        # Get covariates for context + horizon
        cov_window_start = context_series.index[0]
        cov_window_end = prediction_end_time
        cov_window = cov_df.loc[cov_window_start:cov_window_end]
        
        expected_len = len(y) + config.horizon_hours
        if len(cov_window) < expected_len:
            raise ValueError(f"Insufficient covariate data (need {expected_len}, have {len(cov_window)})")
        
        available_covs = [c for c in config.covariates if c in cov_df.columns]
        dynamic_numerical_covariates = {
            cov_name: [cov_window[cov_name].to_numpy()[:expected_len]]
            for cov_name in available_covs
        }
        
        print(f"  Forecasting with covariates: {available_covs}")
        point_fcst, quant_fcst = model.forecast_with_covariates(
            inputs=[y],
            dynamic_numerical_covariates=dynamic_numerical_covariates,
            freq=[0],
        )
    else:
        print("  Forecasting without covariates")
        point_fcst, quant_fcst = model.forecast(
            inputs=[y],
            freq=[0],
        )
    
    # Clip negative values
    forecast_values = point_fcst[0].clip(min=0)
    
    # Calculate metrics
    metrics_dict = calculate_metrics(forecast_values, actual_values)
    
    execution_time = time.time() - start_time
    
    print(f"  MAE (mean): {metrics_dict['mae_mean']:.4f}")
    print(f"  MAE (sum): {metrics_dict['mae_sum']:.2f}")
    print(f"  RMSE (mean): {metrics_dict['rmse_mean']:.4f}")
    print(f"  MAPE (mean): {metrics_dict['mape_mean']:.2f}%")
    print(f"  Execution time: {execution_time:.2f}s")
    
    # Create metrics object
    metrics = ForecastMetrics(
        config_id=config.get_id(),
        context_hours=config.context_hours,
        covariates=config.covariates,
        prediction_date=config.prediction_date,
        horizon_hours=config.horizon_hours,
        forecast_values=forecast_values.tolist(),
        actual_values=actual_values.tolist(),
        execution_time_seconds=execution_time,
        **metrics_dict
    )
    
    return metrics, model

def generate_comparison_report(all_metrics: List[ForecastMetrics], results_dir: Path):
    """Generate a comprehensive comparison report"""
    print(f"\n{'='*60}")
    print("Generating Comparison Report")
    print(f"{'='*60}")
    
    # Create summary dataframe
    summary_data = []
    for m in all_metrics:
        summary_data.append({
            "Context Hours": m.context_hours,
            "Num Covariates": len(m.covariates),
            "Covariates": ", ".join(m.covariates) if m.covariates else "None",
            "Prediction Date": m.prediction_date,
            "MAE Sum": round(m.mae_sum, 2),
            "MAE Mean": round(m.mae_mean, 4),
            "RMSE Mean": round(m.rmse_mean, 4),
            "MAPE Mean %": round(m.mape_mean, 2),
            "Exec Time (s)": round(m.execution_time_seconds, 2),
            "Config ID": m.config_id,
        })
    
    summary_df = pd.DataFrame(summary_data)
    
    # Sort by MAE mean
    summary_df = summary_df.sort_values("MAE Mean")
    
    # Save summary
    summary_csv = results_dir / "benchmark_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSummary saved to {summary_csv}")
    
    # Print summary table
    print("\nBenchmark Summary (sorted by MAE Mean):")
    print(summary_df.to_string(index=False))
    
    # Generate detailed results
    detailed_results = []
    for m in all_metrics:
        result = m.to_dict()
        detailed_results.append(result)
    
    # Save detailed JSON
    json_file = results_dir / "benchmark_detailed.json"
    with open(json_file, 'w') as f:
        json.dump(detailed_results, f, indent=2)
    print(f"\nDetailed results saved to {json_file}")
    
    # Generate MAE by hour breakdown
    mae_by_hour_data = []
    for m in all_metrics:
        for hour, mae in enumerate(m.mae_by_hour, 1):
            mae_by_hour_data.append({
                "Config ID": m.config_id,
                "Context Hours": m.context_hours,
                "Num Covariates": len(m.covariates),
                "Prediction Date": m.prediction_date,
                "Hour": hour,
                "MAE": round(mae, 4),
            })
    
    mae_by_hour_df = pd.DataFrame(mae_by_hour_data)
    mae_by_hour_csv = results_dir / "mae_by_hour.csv"
    mae_by_hour_df.to_csv(mae_by_hour_csv, index=False)
    print(f"MAE by hour breakdown saved to {mae_by_hour_csv}")
    
    # Analysis by context hours
    print("\n" + "="*60)
    print("Analysis by Context Hours:")
    print("="*60)
    context_analysis = summary_df.groupby("Context Hours").agg({
        "MAE Mean": ["mean", "min", "max"],
        "RMSE Mean": ["mean", "min", "max"],
    }).round(4)
    print(context_analysis)
    
    # Analysis by number of covariates
    print("\n" + "="*60)
    print("Analysis by Number of Covariates:")
    print("="*60)
    cov_analysis = summary_df.groupby("Num Covariates").agg({
        "MAE Mean": ["mean", "min", "max"],
        "RMSE Mean": ["mean", "min", "max"],
    }).round(4)
    print(cov_analysis)
    
    # Analysis by prediction date
    print("\n" + "="*60)
    print("Analysis by Prediction Date:")
    print("="*60)
    date_analysis = summary_df.groupby("Prediction Date").agg({
        "MAE Mean": ["mean", "min", "max"],
        "RMSE Mean": ["mean", "min", "max"],
    }).round(4)
    print(date_analysis)
    
    # Best configuration
    best_mae = summary_df["MAE Mean"].min()
    best_row = summary_df[summary_df["MAE Mean"] == best_mae].iloc[0]
    
    print(f"\n{'='*60}")
    print("Best Configuration:")
    print(f"{'='*60}")
    print(f"  Context Hours: {best_row['Context Hours']}")
    print(f"  Covariates: {best_row['Covariates']}")
    print(f"  Prediction Date: {best_row['Prediction Date']}")
    print(f"  MAE Mean: {best_row['MAE Mean']:.4f}")
    print(f"  RMSE Mean: {best_row['RMSE Mean']:.4f}")
    print(f"  MAPE Mean: {best_row['MAPE Mean %']:.2f}%")

def save_individual_forecast(metrics: ForecastMetrics, config: BenchmarkConfig, results_dir: Path):
    """Save individual forecast to CSV"""
    if not cfg.SAVE_INDIVIDUAL_FORECASTS:
        return
    
    pred_start = pd.Timestamp(config.prediction_date, tz=datetime.timezone.utc)
    pred_index = pd.date_range(pred_start, periods=config.horizon_hours, freq="h")
    
    forecast_df = pd.DataFrame({
        "timestamp": pred_index,
        "hour": range(1, config.horizon_hours + 1),
        "forecast": metrics.forecast_values,
        "actual": metrics.actual_values,
        "error": [f - a for f, a in zip(metrics.forecast_values, metrics.actual_values)],
        "abs_error": metrics.mae_by_hour,
        "pct_error": [(f - a) / max(a, 1e-10) * 100 for f, a in zip(metrics.forecast_values, metrics.actual_values)],
    })
    
    forecast_csv = results_dir / f"{config.get_id()}_forecast.csv"
    forecast_df.to_csv(forecast_csv, index=False)

def main():
    """Main benchmarking function"""
    print(f"\n{'='*60}")
    print("TimesFM Benchmarking Suite")
    print(f"{'='*60}\n")
    
    # Create results directory
    results_dir = Path(cfg.RESULTS_DIR)
    results_dir.mkdir(exist_ok=True)
    
    # Load data once
    df, s = load_and_prepare_data(cfg.CSV_PATH)
    ts = s.index
    
    print(f"Data loaded: {len(s)} hourly observations")
    print(f"Date range: {s.index[0]} to {s.index[-1]}")
    
    # Generate all configurations
    configs = []
    for context_hours, covariates, pred_date in itertools.product(
        cfg.CONTEXT_HOURS_OPTIONS,
        cfg.COVARIATE_SETS,
        cfg.PREDICTION_DATES
    ):
        configs.append(BenchmarkConfig(
            context_hours=context_hours,
            covariates=covariates,
            prediction_date=pred_date,
            horizon_hours=cfg.HORIZON_HOURS
        ))
    
    print(f"\nTotal configurations to test: {len(configs)}")
    print(f"  Context hour options: {len(cfg.CONTEXT_HOURS_OPTIONS)}")
    print(f"  Covariate sets: {len(cfg.COVARIATE_SETS)}")
    print(f"  Prediction dates: {len(cfg.PREDICTION_DATES)}")
    print()
    
    # Run benchmarks
    all_metrics = []
    model = None  # Reuse model across runs
    successful = 0
    failed = 0
    
    for i, config in enumerate(configs, 1):
        print(f"\n[{i}/{len(configs)}]")
        try:
            metrics, model = run_single_forecast(config, s, df, ts, model)
            all_metrics.append(metrics)
            save_individual_forecast(metrics, config, results_dir)
            successful += 1
            
        except Exception as e:
            print(f"  ERROR: {str(e)}")
            failed += 1
            continue
    
    # Generate comparison report
    print(f"\n{'='*60}")
    print(f"Benchmark Execution Summary")
    print(f"{'='*60}")
    print(f"Total configs: {len(configs)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    
    if all_metrics:
        generate_comparison_report(all_metrics, results_dir)
    else:
        print("\nNo successful forecasts to compare.")
    
    print(f"\n{'='*60}")
    print("Benchmarking Complete!")
    print(f"{'='*60}")
    print(f"Results saved to: {results_dir.resolve()}")

if __name__ == "__main__":
    main()
