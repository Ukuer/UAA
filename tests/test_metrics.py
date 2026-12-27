import numpy as np

from evaluation.identification import evaluate_identification
from evaluation.verification import evaluate_verification


def test_perfect_separated_embeddings():
    features = []
    for index in range(6):
        vector = np.zeros(8, dtype=np.float32)
        vector[index] = 1.0
        features.append(np.stack([vector, vector.copy()]))
    verification = evaluate_verification(features)
    identification = evaluate_identification(features)
    assert verification["EER_MEAN"] == 0.0
    assert verification["TAR_1E-03_MEAN"] == 1.0
    assert verification["FAR_1E-03_MEAN"] == 0.0
    assert identification["rank1"] == 1.0
    assert identification["rank5"] == 1.0


def test_paper_dataset_selection(monkeypatch):
    import sys
    from evaluate import parse_args
    argv = ["evaluate.py", "--checkpoint", "model.pth"]
    monkeypatch.setattr(sys, "argv", argv + ["--paper-datasets"])
    assert tuple(parse_args().datasets) == ("mpd", "xjtu", "bjtu", "tongji", "polyu", "casia")
    monkeypatch.setattr(sys, "argv", argv + ["--datasets", "bjtu"])
    assert parse_args().datasets == ["bjtu"]
    monkeypatch.setattr(sys, "argv", argv)
    assert parse_args().datasets is None
