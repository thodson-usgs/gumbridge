# umbridge
Estimating measurement uncertainty via a Brownian bridge.

## Installation

```bash
# Install from a GitLab repository
pip install git+https://code.usgs.gov/wma/uncertainty/umbridge.git
```

## Usage

```python
import pandas as pd

from umbridge import (
    site_variances,
    estimate_hyperparameters,
    hierarchical_variance,
)

# Load the demo dataset
df = pd.read_csv("data/readings.csv", parse_dates=["datetime", "last_calibration", "last_cleaning"])

# Compute at-site variances and sample counts
V, N = site_variances(df, drift_bins=[0, 10, 50, 100])

# Estimate hyperparameters for 
params = estimate_hyperparameters(V, N)

# Compute hierarchical variances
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


## Development
To set up a development environment, clone the repository and install the package in editable mode:

```bash
git clone https://code.usgs.gov/wma/uncertainty/umbridge.git
cd umbridge
pip install -e .[dev]
``` 
