from typing import Sequence

import numpy as np

from .metrics import identification_metrics


def evaluate_identification(features: Sequence[np.ndarray]):
    return identification_metrics(features)
