"""
Diagnostic script to test TimesFM covariate shapes
"""
import numpy as np
import timesfm

# Test parameters
CONTEXT_LEN = 32*25  # 30 days
HORIZON_LEN = 24  # 24 hours
NUM_COVARIATES = 7

print("=" * 60)
print("TimesFM Covariate Shape Test")
print("=" * 60)

# Create dummy data
y = np.random.randn(CONTEXT_LEN)
print(f"\nInput y shape: {y.shape}")
print(f"Input y length: {len(y)}")

# Create dummy covariates - THIS IS THE KEY PART
# Each covariate needs CONTEXT + HORIZON length
covariate_length = CONTEXT_LEN + HORIZON_LEN
print(f"\nCovariate length needed: {covariate_length}")

# Method 1: Dictionary of lists of arrays (what TimesFM expects)
dynamic_numerical_covariates = {
    f"cov_{i}": [np.random.randn(covariate_length)]
    for i in range(NUM_COVARIATES)
}

print(f"\nDynamic covariates structure:")
print(f"  Number of covariates: {len(dynamic_numerical_covariates)}")
for name, data in dynamic_numerical_covariates.items():
    print(f"  {name}: type={type(data)}, inner type={type(data[0])}, shape={data[0].shape}")

# Load model
print("\n" + "=" * 60)
print("Loading TimesFM model...")
print("=" * 60)

try:
    model = timesfm.TimesFm(
        hparams=timesfm.TimesFmHparams(
            backend="cpu",
            per_core_batch_size=1,
            horizon_len=HORIZON_LEN,
            context_len=CONTEXT_LEN,
            num_layers=50,
            use_positional_embedding=False,
        ),
        checkpoint=timesfm.TimesFmCheckpoint(
            huggingface_repo_id="google/timesfm-2.0-500m-pytorch"
        ),
    )
    print("Model loaded successfully!")

    print("\n" + "=" * 60)
    print("Testing forecast with covariates...")
    print("=" * 60)

    point_fcst, quant_fcst = model.forecast_with_covariates(
        inputs=[y],
        dynamic_numerical_covariates=dynamic_numerical_covariates,
        freq=[0],
    )

    print(f"\nSUCCESS!")
    print(f"Point forecast shape: {point_fcst.shape}")
    if quant_fcst is not None:
        print(f"Quantile forecast shape: {quant_fcst.shape}")

except Exception as e:
    print(f"\nERROR: {e}")
    print(f"\nTroubleshooting info:")
    print(f"  Context length: {CONTEXT_LEN}")
    print(f"  Horizon length: {HORIZON_LEN}")
    print(f"  Input shape: {y.shape}")
    print(f"  Covariate length: {covariate_length}")
    print(f"  Number of covariates: {NUM_COVARIATES}")

    # Try without covariates to see if model works at all
    print("\n" + "=" * 60)
    print("Testing forecast WITHOUT covariates...")
    print("=" * 60)
    try:
        point_fcst, quant_fcst = model.forecast(
            inputs=[y],
            freq=[0],
        )
        print("Model works without covariates!")
        print(f"Point forecast shape: {point_fcst.shape}")
    except Exception as e2:
        print(f"Model also fails without covariates: {e2}")