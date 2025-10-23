import datetime

import pandas as pd
import numpy as np
from pathlib import Path
import sys
import timesfm
import jax

# --------------------------------
CSV_PATH = "raw_data.csv"
TS_COL = "timestamp"
VAL_COL = "pv"
TZ = "UTC"

HORIZON_HOURS = 24
CONTEXT_HOURS = 32*25
prediction_start_time = pd.Timestamp(year=2025, month=9, day=1, hour=0, minute=0, second=0, tzinfo=datetime.timezone.utc)
prediction_end_time = prediction_start_time + pd.Timedelta(hours=HORIZON_HOURS - 1)

# Define which covariates to use (must exist in CSV)
# These should be weather forecasts or features available for future periods
COVARIATE_COLS = [
    "temp_c",
    "wind_kph",
    "cloud",
    "humidity",
    "dni",
    "dhi",
    "ghi",
]

OUT_CSV = "timesfm_forecast_24h_with_covariates.csv"
# --------------------------------

print("=" * 60)
print("TimesFM Forecast with Covariates")
print("=" * 60)

# 1) Load data
print(f"\nLoading data from {CSV_PATH}...")
df = pd.read_csv(CSV_PATH)
print(f"Columns found: {list(df.columns)}")

# 2) Make a proper hourly time index in DK time (handles DST)
ts = pd.to_datetime(df[TS_COL], utc=True)
#ts = ts.dt.tz_convert("Europe/Copenhagen")

# 3) Create target series
s = pd.Series(pd.to_numeric(df[VAL_COL], errors="coerce").values, index=ts).dropna()
s = s.sort_index().asfreq("h")

# 4) Prepare covariate dataframe if using covariates
print(f"\nUsing covariates: {COVARIATE_COLS}")

# Check which covariates exist
available_covs = [c for c in COVARIATE_COLS if c in df.columns]
missing_covs = [c for c in COVARIATE_COLS if c not in df.columns]

if missing_covs:
    print(f"WARNING: Missing covariates in CSV: {missing_covs}")

if not available_covs:
    print("ERROR: No covariates found in CSV. Disabling covariate mode.")
    USE_COVARIATES = False
    sys.exit(1)

# 5) Extract context window
if len(s) == 0:
    raise ValueError("No valid data points after parsing.")

context_start_time = prediction_start_time - pd.Timedelta(hours=CONTEXT_HOURS)
context_end_time = prediction_start_time - pd.Timedelta(hours=1)
print(context_start_time, context_end_time)
context_series = s.loc[context_start_time:context_end_time]
y = context_series.to_numpy()

print(f"\nContext window: {context_series.index[0]} to {context_series.index[-1]}")
print(f"Context length: {len(y)} hours")

# 6) Load model
print("\n" + "=" * 60)
print("Loading TimesFM with covariate support...")
print("=" * 60)
model = timesfm.TimesFm(
    hparams=timesfm.TimesFmHparams(
        backend="cpu",  # Change to "gpu" if available
        per_core_batch_size=1,
        horizon_len=HORIZON_HOURS,
        context_len=min(len(y), CONTEXT_HOURS),
        num_layers=50,
        use_positional_embedding=False,
    ),
    checkpoint=timesfm.TimesFmCheckpoint(
        huggingface_repo_id="google/timesfm-2.0-500m-pytorch"
    ),
)
print("Model loaded successfully!")

cov_data = {}
for col in available_covs:
    cov_data[col] = pd.to_numeric(df[col], errors="coerce").values

cov_df = pd.DataFrame(cov_data, index=ts)
cov_df = cov_df.sort_index()

# Get covariates for BOTH context AND horizon
cov_window_start = context_series.index[0]
cov_window_end = prediction_end_time  # Changed from context_series.index[-1]
cov_window = cov_df.loc[cov_window_start:cov_window_end]

# Ensure we have exactly context + horizon hours
expected_len = len(y) + HORIZON_HOURS  # Changed from just len(y)
if len(cov_window) < expected_len:
    print(f"ERROR: Not enough covariate data. Need {expected_len}, have {len(cov_window)}")
    raise ValueError("Insufficient covariate data for forecasting")

# Prepare dynamic numerical covariates dictionary
dynamic_numerical_covariates = {
    cov_name: [cov_window[cov_name].to_numpy()[:expected_len]]
    for cov_name in available_covs  # Also changed from COVARIATE_COLS to available_covs
}
print(f"Covariates prepared for {expected_len} hours ({len(y)} context + {HORIZON_HOURS} horizon)")

# 7) Forecast with covariates
print("\nGenerating forecast with covariates...")
point_fcst, quant_fcst = model.forecast_with_covariates(
    inputs=[y],
    dynamic_numerical_covariates=dynamic_numerical_covariates,
    freq=[0],  # 0 = high frequency (hourly)
)

# 8) Build output dataframe
pred_index = pd.date_range(
    prediction_start_time,
    prediction_end_time,
    freq="h"
)
out = pd.DataFrame({
    "timestamp": pred_index,
    "point_mean": point_fcst[0].clip(min=0),
})

# 9) Save results
out.to_csv(OUT_CSV, index=False)

print("\n" + "=" * 60)
print("Forecast Results")
print("=" * 60)
print(out)
print(f"\nSaved forecast to {Path(OUT_CSV).resolve()}")
print(f"Covariate columns: {available_covs}")