# gumbridge

`gumbridge` estimates uncertainty in environmental time‑series data affected by
three primary error components:
fouling (bio or physical),
calibration drift,
and sensor noise.

The name blends “GUM” (Guide to the Expression of Uncertainty in Measurement)
with “bridge”, referencing the Brownian bridge assumption used to interpolate
variance between fouling or calibration checks.

## Installation

```bash
pip install git+https://code.usgs.gov/wma/uncertainty/gumbridge.git
```

Optional extras:

- `pip install gumbridge[mle]` experimental maximum-likelihood regionalization.
- `pip install gumbridge[dev]` development environment.
- `pip install gumbridge[demo]` adds Matplotlib for demos.

## Quick Usage

```python
from pathlib import Path

import pandas as pd

from gumbridge import (
    site_variances,            # Compute per‑site instantaneous variances & counts
    estimate_hyperparameters,  # Fit hierarchical (population) parameters
    hierarchical_variance,     # Pool site variances using the population estimate
)

df = pd.read_csv(
    "examples/readings.csv",
    parse_dates=["datetime", "last_calibration", "last_cleaning"],
)


# Compute at-site variances (V) and sample counts (N)
V, N = site_variances(df, drift_bins=[0, 10, 50, 100])

# Estimate population hyperparameters
params = estimate_hyperparameters(V, N)

# Compute the pooled variances
Vp = hierarchical_variance(V, N, params)

print(Vp)
```

Output:

```
                  Vf      Vd_0      Vd_1      Vd_2      Vd_3
station_id                                                  
STA001      0.014371  0.027718  0.021472  0.047768  0.017446
STA002      0.011256  0.023044  0.017807  0.034138  0.011448
STA003      0.015248  0.031900  0.021006  0.023607  0.014053
STA004      0.017172  0.023808  0.024833  0.016508  0.013347
STA005      0.018229  0.027036  0.017808  0.016513  0.021151
...
```

The columns represent instantaneous variance components per site:

- `Vf` : fouling variance (per station)
- `Vd_*` : calibration drift variance by bin (one column per calibration standard range)

Drift variance is stratified by the calibration standard value using the
provided `drift_bins` (here: 0, 10, 50, 100).


These component variances, together with sensor noise, can be propagated
between consecutive checkpoints using a Brownian bridge formulation
to obtain a full time‑resolved uncertainty envelope for a continuous record.


## Example Scripts


```bash
cd gumbridge
python -m scripts.generate_example_input
python -m scripts.compute_variances
python -m scripts.ci_demo --output-dir ./outputs
```

By default, scripts write outputs to the directory you launch them from. Use `--output-dir`
with `scripts.ci_demo` to change the location of generated charts and tables.


## Development
Clone the repository and install in editable mode with development extras:

```bash
git clone https://code.usgs.gov/wma/uncertainty/gumbridge.git
cd gumbridge
pip install -e .[dev]
``` 

## Citation
Hodson, T.O. and Schwarz, G., 2025. `gumbridge`: a Python package for estimating
uncertainty in environmental time‑series data. U.S. Geological Survey software
release. https://doi.org/10.5066/P13Y9RCF.
