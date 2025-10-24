# benchmark_config.py
# Configuration file for TimesFM benchmarking
import datetime
import random

# Data paths
DATA_PATHS = [
    "raw_data.csv",
    #"raw_data_2.csv"
]
TS_COL = "timestamp"
VAL_COL = "pv"
TZ = "UTC"

# Forecast horizon
HORIZON_HOURS = 24

# Context window lengths to test (in hours)
CONTEXT_HOURS_OPTIONS = [
    #32 * 6,  # approximately 1 week
    #32 * 11,  # approximately 2 weeks
    #32 * 16,  # approximately 3 weeks
    32 * 23,  # ~800 hours (original default)
    #32 * 35,  # ~800 hours (original default)
]

# Covariate combinations to test
COVARIATE_SETS = [
    # No covariates baseline
    #[],

    # Weather features only
    #["temp_c", "wind_kph", "cloud", "humidity"],

    # Solar radiation only
    #["dni", "dhi", "ghi"],

    # Temperature and solar
    ["temp_c", "dni", "dhi", "ghi"],

    # Temperature and solar and PV-lib
    #["temp_c", "cloud", "dni", "dhi", "ghi", "pv_lib_prediction"],

    # All available covariates
    #["temp_c","wind_kph","feelslike_c","precip_mm","cloud","humidity","chance_of_rain","chance_of_snow","uv","short_rad","diff_rad","hour","day_of_week","month","weekend","dni","dhi","ghi","pv_lib_prediction"],
]

# Prediction dates to test (YYYY-MM-DD format)
# These should be dates where you have actual data for comparison
PREDICTION_DATES = []
start_date = datetime.date(2025,7,3)
end_date = datetime.date(2025,10,10)
current_date = start_date
while current_date <= end_date:
    if random.random() <= 1:
        PREDICTION_DATES.append(current_date.strftime("%Y-%m-%d"))
    current_date += datetime.timedelta(days=1)

# Model parameters
MODEL_CONFIG = {
    "backend": "cpu",  # Change to "gpu" if available
    "per_core_batch_size": 1,
    "num_layers": 50,
    "use_positional_embedding": False,
    "huggingface_repo_id": "google/timesfm-2.0-500m-pytorch",
}

# Output settings
RESULTS_DIR = "benchmark_results"
SAVE_INDIVIDUAL_FORECASTS = True  # Save each forecast to CSV
GENERATE_PLOTS = False  # Set to True to generate visualization plots

# SARIMAX orders
SARIMAX_ORDERS = [
    ((2, 0, 0), (1, 0, 1, 24)),
    #((2, 1, 2), (1, 1, 1, 24)),
]

# --------------------------------
# Forecast Scenario Configuration
# --------------------------------
FORECAST_SCENARIOS = [
    {
        "name": "midnight_forecast",
        "description": "Forecast next 24 hours starting from 00:00 (no same-day data)",
        "update_hour": 0,  # When we make the forecast
        "forecast_start_offset": 0,  # Forecast starts 0 hours after update
        "forecast_horizon": 24,
        "use_intraday_data": False,
    },
    {
        "name": "noon_forecast",
        "description": "Forecast next 24 hours starting from 12:00 (with morning data)",
        "update_hour": 12,  # When we make the forecast (noon)
        "forecast_start_offset": 0,  # Forecast starts immediately (12:00 same day)
        "forecast_horizon": 24,  # Full 24 hours ahead
        "use_intraday_data": True,
    },
]