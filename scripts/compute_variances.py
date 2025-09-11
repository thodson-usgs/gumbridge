import pandas as pd

from gumbridge import (
    estimate_hyperparameters,
    hierarchical_variance,
    site_variances,
)

df = pd.read_csv(
    "examples/readings.csv",
    parse_dates=["datetime", "last_calibration", "last_cleaning"]
)

V, N = site_variances(df, drift_bins=[0, 10, 50, 100])

params = estimate_hyperparameters(V, N)

Vp = hierarchical_variance(V, N, params)

print("Posterior instantaneous variances:")
print(Vp)
