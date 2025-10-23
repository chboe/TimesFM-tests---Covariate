import datetime
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import timesfm
import jax
from typing import List, Dict, Any, Optional, Tuple
import json
from dataclasses import dataclass, asdict
import itertools
import time
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings
warnings.filterwarnings('ignore')

# Import your config
import benchmark_config as cfg

# --------------------------------
# Data Classes
# --------------------------------
@dataclass
class ModelConfig:
    model_type: str  # "timesfm" or "sarimax"
    context_hours: int
    covariates: List[str]
    prediction_date: str
    horizon_hours: int = cfg.HORIZON_HOURS
    
    # SARIMAX specific parameters
    sarimax_order: Optional[Tuple[int, int, int]] = None
    sarimax_seasonal_order: Optional[Tuple[int, int, int, int]] = None
    
    def get_id(self) -> str:
        """Generate unique identifier for this configuration"""
        cov_str = "_".join(self.covariates) if self.covariates else "nocov"
        if self.model_type == "sarimax":
            order_str = f"_{self.sarimax_order}_{self.sarimax_seasonal_order}"
            return f"SARIMAX_ctx{self.context_hours}_date{self.prediction_date}_{cov_str}{order_str}"
        else:
            return f"TimesFM_ctx{self.context_hours}_date{self.prediction_date}_{cov_str}"
    
    def get_short_name(self) -> str:
        """Generate human-readable name"""
        cov_count = len(self.covariates)
        cov_str = f"{cov_count}cov" if cov_count > 0 else "nocov"
        return f"{self.model_type}_{self.context_hours}h_{cov_str}_{self.prediction_date}"

@dataclass
class ForecastMetrics:
    config_id: str
    model_type: str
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
    training_time_seconds: float = 0.0
    
    # SARIMAX specific
    sarimax_order: Optional[Tuple[int, int, int]] = None
    sarimax_seasonal_order: Optional[Tuple[int, int, int, int]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

# --------------------------------
# SARIMAX Functions
# --------------------------------
def train_sarimax_manual(
    training_data: pd.DataFrame,
    timezone: str,
    localize_data: bool,
    endogenous_var: str,
    exogenous_vars: List[str],
    order: Tuple[int, int, int],
    seasonal_order: Tuple[int, int, int, int],
) -> SARIMAX:
    """Train SARIMAX model"""
    print(f"  Training SARIMAX with order={order}, seasonal_order={seasonal_order}")
    
    # Prepare data
    if localize_data and timezone:
        training_data = training_data.copy()
        if training_data.index.tz is None:
            training_data.index = training_data.index.tz_localize(timezone)
        else:
            training_data.index = training_data.index.tz_convert(timezone)
    
    endog = training_data[endogenous_var]
    exog = training_data[exogenous_vars] if exogenous_vars else None
    
    # Train model
    model = SARIMAX(
        endog,
        exog=exog,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    
    fitted_model = model.fit(disp=False, maxiter=200)
    return fitted_model

def forecast_sarimax(
    model: SARIMAX,
    forecasting_data: pd.DataFrame,
    exogenous_vars: List[str],
    endogenous_var: str,
    steps: int,
    timezone: Optional[str] = None,
    localize_data: bool = False,
) -> pd.Series:
    """Generate SARIMAX forecast"""
    forecasting_data = forecasting_data.copy()
    
    if exogenous_vars:
        exog = forecasting_data[exogenous_vars].astype(float)
    else:
        exog = None
    
    if localize_data and timezone:
        if exog is not None:
            if exog.index.tz is None:
                exog.index = exog.index.tz_localize('UTC')
            exog = exog.tz_convert(timezone)
    
    model_forecast = model.get_forecast(steps=steps, exog=exog)
    forecast = model_forecast.predicted_mean
    
    if localize_data and timezone:
        forecast.index = forecast.index.tz_convert("UTC")
    
    return forecast

# --------------------------------
# Helper Functions
# --------------------------------
def load_and_prepare_data(csv_path: str) -> Tuple[pd.DataFrame, pd.Series]:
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
        print("  WARNING: No covariates available")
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

# --------------------------------
# Forecasting Functions
# --------------------------------
def run_timesfm_forecast(
    config: ModelConfig,
    s: pd.Series,
    df: pd.DataFrame,
    ts: pd.DatetimeIndex,
    model=None
) -> Tuple[ForecastMetrics, Any]:
    """Run TimesFM forecast"""
    start_time = time.time()
    
    # Define time windows
    prediction_start_time = pd.Timestamp(config.prediction_date, tz=datetime.timezone.utc)
    prediction_end_time = prediction_start_time + pd.Timedelta(hours=config.horizon_hours - 1)
    context_start_time = prediction_start_time - pd.Timedelta(hours=config.context_hours)
    context_end_time = prediction_start_time - pd.Timedelta(hours=1)
    
    # Extract context window
    context_series = s.loc[context_start_time:context_end_time]
    if len(context_series) == 0:
        raise ValueError(f"No context data available for {config.prediction_date}")
    
    y = context_series.to_numpy()
    
    # Extract actual values
    actual_series = s.loc[prediction_start_time:prediction_end_time]
    if len(actual_series) < config.horizon_hours:
        raise ValueError(f"Insufficient actual data for evaluation")
    
    actual_values = actual_series.to_numpy()[:config.horizon_hours]
    
    # Load model if not provided
    load_start = time.time()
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
    training_time = time.time() - load_start
    
    # Prepare covariates if needed
    if config.covariates:
        cov_df = prepare_covariates(df, config.covariates, ts)
        if cov_df is None:
            raise ValueError("Failed to prepare covariates")
        
        cov_window_start = context_series.index[0]
        cov_window_end = prediction_end_time
        cov_window = cov_df.loc[cov_window_start:cov_window_end]
        
        expected_len = len(y) + config.horizon_hours
        if len(cov_window) < expected_len:
            raise ValueError(f"Insufficient covariate data")
        
        available_covs = [c for c in config.covariates if c in cov_df.columns]
        dynamic_numerical_covariates = {
            cov_name: [cov_window[cov_name].to_numpy()[:expected_len]]
            for cov_name in available_covs
        }
        
        point_fcst, quant_fcst = model.forecast_with_covariates(
            inputs=[y],
            dynamic_numerical_covariates=dynamic_numerical_covariates,
            freq=[0],
        )
    else:
        point_fcst, quant_fcst = model.forecast(
            inputs=[y],
            freq=[0],
        )
    
    forecast_values = point_fcst[0].clip(min=0)
    
    # Calculate metrics
    metrics_dict = calculate_metrics(forecast_values, actual_values)
    execution_time = time.time() - start_time
    
    metrics = ForecastMetrics(
        config_id=config.get_id(),
        model_type="TimesFM",
        context_hours=config.context_hours,
        covariates=config.covariates,
        prediction_date=config.prediction_date,
        horizon_hours=config.horizon_hours,
        forecast_values=forecast_values.tolist(),
        actual_values=actual_values.tolist(),
        execution_time_seconds=execution_time,
        training_time_seconds=training_time,
        **metrics_dict
    )
    
    return metrics, model

def run_sarimax_forecast(
    config: ModelConfig,
    s: pd.Series,
    df: pd.DataFrame,
    ts: pd.DatetimeIndex,
) -> ForecastMetrics:
    """Run SARIMAX forecast"""
    start_time = time.time()
    
    # Define time windows
    prediction_start_time = pd.Timestamp(config.prediction_date, tz=datetime.timezone.utc)
    prediction_end_time = prediction_start_time + pd.Timedelta(hours=config.horizon_hours - 1)
    context_start_time = prediction_start_time - pd.Timedelta(hours=config.context_hours)
    context_end_time = prediction_start_time - pd.Timedelta(hours=1)
    
    # Extract context window
    context_series = s.loc[context_start_time:context_end_time]
    if len(context_series) == 0:
        raise ValueError(f"No context data available for {config.prediction_date}")
    
    # Extract actual values
    actual_series = s.loc[prediction_start_time:prediction_end_time]
    if len(actual_series) < config.horizon_hours:
        raise ValueError(f"Insufficient actual data for evaluation")
    
    actual_values = actual_series.to_numpy()[:config.horizon_hours]
    
    # Prepare training data
    training_df = pd.DataFrame({cfg.VAL_COL: context_series})
    
    # Add covariates if needed
    available_covs = []
    if config.covariates:
        cov_df = prepare_covariates(df, config.covariates, ts)
        if cov_df is not None:
            training_cov = cov_df.loc[context_start_time:context_end_time]
            available_covs = [c for c in config.covariates if c in cov_df.columns]
            for cov in available_covs:
                training_df[cov] = training_cov[cov]
    
    # Train SARIMAX
    train_start = time.time()
    model = train_sarimax_manual(
        training_data=training_df,
        timezone="UTC",
        localize_data=False,
        endogenous_var=cfg.VAL_COL,
        exogenous_vars=available_covs,
        order=config.sarimax_order,
        seasonal_order=config.sarimax_seasonal_order,
    )
    training_time = time.time() - train_start
    
    # Prepare forecasting data
    forecast_dates = pd.date_range(
        prediction_start_time,
        prediction_end_time,
        freq="h"
    )
    forecasting_df = pd.DataFrame(index=forecast_dates)
    
    if available_covs:
        forecast_cov = cov_df.loc[prediction_start_time:prediction_end_time]
        for cov in available_covs:
            forecasting_df[cov] = forecast_cov[cov]
    
    # Generate forecast
    forecast_series = forecast_sarimax(
        model=model,
        forecasting_data=forecasting_df,
        exogenous_vars=available_covs,
        endogenous_var=cfg.VAL_COL,
        steps=config.horizon_hours,
        timezone="UTC",
        localize_data=False,
    )
    
    forecast_values = forecast_series.values.clip(min=0)
    
    # Calculate metrics
    metrics_dict = calculate_metrics(forecast_values, actual_values)
    execution_time = time.time() - start_time
    
    metrics = ForecastMetrics(
        config_id=config.get_id(),
        model_type="SARIMAX",
        context_hours=config.context_hours,
        covariates=config.covariates,
        prediction_date=config.prediction_date,
        horizon_hours=config.horizon_hours,
        forecast_values=forecast_values.tolist(),
        actual_values=actual_values.tolist(),
        execution_time_seconds=execution_time,
        training_time_seconds=training_time,
        sarimax_order=config.sarimax_order,
        sarimax_seasonal_order=config.sarimax_seasonal_order,
        **metrics_dict
    )
    
    return metrics

# --------------------------------
# Reporting Functions
# --------------------------------
def generate_comparison_report(all_metrics: List[ForecastMetrics], results_dir: Path):
    """Generate comprehensive comparison report"""
    print(f"\n{'='*60}")
    print("Generating Comparison Report")
    print(f"{'='*60}")
    
    # Create summary dataframe
    summary_data = []
    for m in all_metrics:
        summary_data.append({
            "Model": m.model_type,
            "Context Hours": m.context_hours,
            "Num Covariates": len(m.covariates),
            "Covariates": ", ".join(m.covariates) if m.covariates else "None",
            "Prediction Date": m.prediction_date,
            "MAE Sum": round(m.mae_sum, 2),
            "MAE Mean": round(m.mae_mean, 4),
            "RMSE Mean": round(m.rmse_mean, 4),
            "MAPE Mean %": round(m.mape_mean, 2),
            "Train Time (s)": round(m.training_time_seconds, 2),
            "Total Time (s)": round(m.execution_time_seconds, 2),
            "Config ID": m.config_id,
        })
    
    summary_df = pd.DataFrame(summary_data)
    
    # Sort by MAE mean
    summary_df = summary_df.sort_values("MAE Mean")
    
    # Save summary
    summary_csv = results_dir / "comparison_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSummary saved to {summary_csv}")
    
    # Print summary
    print("\nComparison Summary (sorted by MAE Mean):")
    print(summary_df.to_string(index=False))
    
    # Model comparison
    print("\n" + "="*60)
    print("Model Performance Comparison:")
    print("="*60)
    model_comparison = summary_df.groupby("Model").agg({
        "MAE Mean": ["mean", "min", "max", "std"],
        "RMSE Mean": ["mean", "min", "max"],
        "Total Time (s)": ["mean", "sum"],
    }).round(4)
    print(model_comparison)
    
    # Best per model
    print("\n" + "="*60)
    print("Best Configuration Per Model:")
    print("="*60)
    for model_type in summary_df["Model"].unique():
        model_df = summary_df[summary_df["Model"] == model_type]
        best_row = model_df.iloc[0]
        print(f"\n{model_type}:")
        print(f"  MAE Mean: {best_row['MAE Mean']:.4f}")
        print(f"  RMSE Mean: {best_row['RMSE Mean']:.4f}")
        print(f"  Context: {best_row['Context Hours']}h")
        print(f"  Covariates: {best_row['Covariates']}")
        print(f"  Date: {best_row['Prediction Date']}")
    
    # Save detailed JSON
    detailed_results = [m.to_dict() for m in all_metrics]
    json_file = results_dir / "comparison_detailed.json"
    with open(json_file, 'w') as f:
        json.dump(detailed_results, f, indent=2)
    print(f"\nDetailed results saved to {json_file}")
    
    # MAE by hour
    mae_by_hour_data = []
    for m in all_metrics:
        for hour, mae in enumerate(m.mae_by_hour, 1):
            mae_by_hour_data.append({
                "Model": m.model_type,
                "Config ID": m.config_id,
                "Context Hours": m.context_hours,
                "Prediction Date": m.prediction_date,
                "Hour": hour,
                "MAE": round(mae, 4),
            })
    
    mae_by_hour_df = pd.DataFrame(mae_by_hour_data)
    mae_by_hour_csv = results_dir / "comparison_mae_by_hour.csv"
    mae_by_hour_df.to_csv(mae_by_hour_csv, index=False)
    print(f"MAE by hour saved to {mae_by_hour_csv}")

def save_individual_forecast(metrics: ForecastMetrics, results_dir: Path):
    """Save individual forecast to CSV"""
    pred_start = pd.Timestamp(metrics.prediction_date, tz=datetime.timezone.utc)
    pred_index = pd.date_range(pred_start, periods=metrics.horizon_hours, freq="h")
    
    forecast_df = pd.DataFrame({
        "timestamp": pred_index,
        "hour": range(1, metrics.horizon_hours + 1),
        "forecast": metrics.forecast_values,
        "actual": metrics.actual_values,
        "error": [f - a for f, a in zip(metrics.forecast_values, metrics.actual_values)],
        "abs_error": metrics.mae_by_hour,
    })
    
    forecast_csv = results_dir / f"{metrics.config_id}_forecast.csv"
    forecast_df.to_csv(forecast_csv, index=False)

# --------------------------------
# Main Function
# --------------------------------
def main():
    """Main comparison function"""
    print(f"\n{'='*60}")
    print("TimesFM vs SARIMAX Comparison Benchmark")
    print(f"{'='*60}\n")
    
    # Create results directory
    results_dir = Path("comparison_results")
    results_dir.mkdir(exist_ok=True)
    
    # Load data
    df, s = load_and_prepare_data(cfg.CSV_PATH)
    ts = s.index
    
    print(f"Data loaded: {len(s)} hourly observations")
    print(f"Date range: {s.index[0]} to {s.index[-1]}\n")
    
    # Generate configurations
    configs = []
    
    # TimesFM configs
    for context_hours, covariates, pred_date in itertools.product(
        cfg.CONTEXT_HOURS_OPTIONS,
        cfg.COVARIATE_SETS,
        cfg.PREDICTION_DATES
    ):
        configs.append(ModelConfig(
            model_type="timesfm",
            context_hours=context_hours,
            covariates=covariates,
            prediction_date=pred_date,
            horizon_hours=cfg.HORIZON_HOURS
        ))
    
    # SARIMAX configs - you can customize these
    SARIMAX_ORDERS = [
        ((2, 0, 0), (1, 0, 1, 24)),  # Simple hourly seasonal
        #((2, 1, 2), (1, 1, 1, 24)),  # More complex
    ]
    
    for context_hours, covariates, pred_date, (order, seasonal_order) in itertools.product(
        cfg.CONTEXT_HOURS_OPTIONS,
        cfg.COVARIATE_SETS,
        cfg.PREDICTION_DATES,
        SARIMAX_ORDERS
    ):
        configs.append(ModelConfig(
            model_type="sarimax",
            context_hours=context_hours,
            covariates=covariates,
            prediction_date=pred_date,
            horizon_hours=cfg.HORIZON_HOURS,
            sarimax_order=order,
            sarimax_seasonal_order=seasonal_order,
        ))
    
    print(f"Total configurations: {len(configs)}")
    print(f"  TimesFM: {sum(1 for c in configs if c.model_type == 'timesfm')}")
    print(f"  SARIMAX: {sum(1 for c in configs if c.model_type == 'sarimax')}\n")
    
    # Run benchmarks
    all_metrics = []
    timesfm_model = None
    successful = 0
    failed = 0
    
    for i, config in enumerate(configs, 1):
        print(f"\n[{i}/{len(configs)}] {config.get_short_name()}")
        print(f"{'='*60}")
        
        try:
            if config.model_type == "timesfm":
                metrics, timesfm_model = run_timesfm_forecast(config, s, df, ts, timesfm_model)
            else:
                metrics = run_sarimax_forecast(config, s, df, ts)
            
            all_metrics.append(metrics)
            save_individual_forecast(metrics, results_dir)
            successful += 1
            
            print(f"  ✓ MAE Mean: {metrics.mae_mean:.4f}")
            print(f"  ✓ RMSE Mean: {metrics.rmse_mean:.4f}")
            print(f"  ✓ Time: {metrics.execution_time_seconds:.2f}s")
            
        except Exception as e:
            print(f"  ✗ ERROR: {str(e)}")
            failed += 1
            continue
    
    # Generate report
    print(f"\n{'='*60}")
    print(f"Execution Summary")
    print(f"{'='*60}")
    print(f"Total: {len(configs)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    
    if all_metrics:
        generate_comparison_report(all_metrics, results_dir)
    else:
        print("\nNo successful forecasts.")
    
    print(f"\n{'='*60}")
    print("Comparison Complete!")
    print(f"{'='*60}")
    print(f"Results saved to: {results_dir.resolve()}")

if __name__ == "__main__":
    main()
