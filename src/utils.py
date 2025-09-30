import os, random, numpy as np
import pandas as pd
import sklearn

def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

def clip_range(arr, lo=0.0, hi=10.0):
    """Clip predictions into [lo, hi]."""
    return np.clip(arr, lo, hi)

def print_versions() -> None:
    """Print library versions for reproducibility logs."""
    print(f"Python hash seed: {os.environ.get('PYTHONHASHSEED','(unset)')}")
    print(f"pandas: {pd.__version__} | numpy: {np.__version__} | scikit-learn: {sklearn.__version__}")
