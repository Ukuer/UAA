from typing import Sequence

import numpy as np

from .metrics import verification_metrics


def evaluate_verification(features: Sequence[np.ndarray], nfold: int = 2):
    return verification_metrics(features, nfold=nfold)
