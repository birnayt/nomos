"""nomos: Parameter-free causal GRN inference and nonlinear in-silico perturbation."""
from .api import GRNResult, Nomos, fit

__all__ = ["Nomos", "GRNResult", "fit", "__version__"]
__version__ = "1.0.1"
