# Expose key functions in the gumbridge namespace
from .model import CombinedErrorModel as CombinedErrorModel
from .regionalization import estimate_hyperparameters as estimate_hyperparameters
from .regionalization import hierarchical_variance as hierarchical_variance
from .variances import site_variances as site_variances
