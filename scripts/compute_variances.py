import pandas as pd

from umbridge import (
    site_variances,
    estimate_hyperparameters,
    hierarchical_variance,
)

df = pd.read_csv("examples/readings.csv", parse_dates=["datetime", "last_calibration", "last_cleaning"])

S, N = site_variances(df, drift_bins=[0,10,50,100])

params = estimate_hyperparameters(S, N)

Sp = hierarchical_variance(S, N, params)

print("Posterior instantaneous variances:")
print(Sp)

