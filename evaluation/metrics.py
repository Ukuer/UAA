from collections import OrderedDict
from typing import Sequence

import numpy as np
from scipy import interpolate
from sklearn import metrics
from sklearn.model_selection import KFold


def cosine_scores(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Cosine similarity for already L2-normalized embeddings."""
    return np.dot(left, right.T)


def pairwise_scores(features: Sequence[np.ndarray]):
    genuine = []
    for identity_features in features:
        lower_triangle = np.tril_indices(identity_features.shape[0], -1)
        genuine.extend(cosine_scores(identity_features, identity_features)[lower_triangle].tolist())
    impostor = []
    for i in range(len(features) - 1):
        for j in range(i + 1, len(features)):
            impostor.extend(cosine_scores(features[i], features[j]).ravel().tolist())
    return genuine, impostor


def tar_at_far(threshold: float, scores: np.ndarray, actual_same: np.ndarray):
    predicted_same = scores >= threshold
    actual_same = actual_same.astype(bool)
    true_accept = np.sum(np.logical_and(predicted_same, actual_same))
    false_accept = np.sum(np.logical_and(predicted_same, np.logical_not(actual_same)))
    n_same = np.sum(actual_same)
    n_different = np.sum(np.logical_not(actual_same))
    return float(true_accept) / float(n_same), float(false_accept) / float(n_different)


def verification_metrics(features: Sequence[np.ndarray], nfold: int = 2) -> OrderedDict:
    genuine, impostor = pairwise_scores(features)
    if len(genuine) == 0 or len(impostor) == 0:
        raise ValueError("Verification needs at least two images and two identities")
    labels = np.array([1] * len(genuine) + [0] * len(impostor), dtype=np.int32)
    scores = np.array(genuine + impostor, dtype=np.float32)
    kfold = KFold(n_splits=nfold, shuffle=True, random_state=42)
    far_targets = [1e-3, 1e-4, 1e-5, 1e-6]
    tar_values = np.zeros((nfold, len(far_targets)), dtype=np.float64)
    far_values = np.zeros((nfold, len(far_targets)), dtype=np.float64)
    eer_values = np.zeros(nfold, dtype=np.float64)

    for fold, (fit_idx, holdout_idx) in enumerate(kfold.split(np.arange(len(labels)))):
        fpr, tpr, thresholds = metrics.roc_curve(labels[fit_idx], scores[fit_idx])
        threshold_at_fpr = interpolate.interp1d(fpr, thresholds, kind="linear")
        fnr = 1.0 - tpr
        eer_index = np.nanargmin(np.abs(fpr - fnr))
        eer_values[fold] = (fpr[eer_index] + fnr[eer_index]) / 2.0
        for target_index, target_far in enumerate(far_targets):
            threshold = threshold_at_fpr(target_far) if np.max(fpr) >= target_far else -1.0
            tar_values[fold, target_index], far_values[fold, target_index] = tar_at_far(
                threshold, scores[holdout_idx], labels[holdout_idx]
            )

    results = OrderedDict()
    results["EER_MEAN"] = float(np.mean(eer_values))
    results["EER_STD"] = float(np.std(eer_values))
    for index, target_far in enumerate(far_targets):
        results[f"TAR_{target_far:.0E}_MEAN"] = float(np.mean(tar_values[:, index]))
        results[f"TAR_{target_far:.0E}_STD"] = float(np.std(tar_values[:, index]))
        results[f"FAR_{target_far:.0E}_MEAN"] = float(np.mean(far_values[:, index]))
    return results


def rank_n_accuracy(similarity: np.ndarray, ground_truth: Sequence[int], n: int) -> float:
    if similarity.shape[0] == 0 or similarity.shape[1] < n:
        raise ValueError(f"Rank-{n} requires at least {n} gallery identities")
    rows = np.arange(similarity.shape[0])
    ground_truth = np.asarray(ground_truth)
    ground_truth_scores = similarity[rows, ground_truth]
    rank_n_score = np.sort(similarity, axis=1)[:, -n]
    return float(np.sum(ground_truth_scores >= rank_n_score) / similarity.shape[0])


def identification_metrics(features: Sequence[np.ndarray]) -> OrderedDict:
    if len(features) < 5:
        raise ValueError("Rank-1/5 identification needs at least five identities")
    if any(len(identity_features) < 2 for identity_features in features):
        raise ValueError("Each identity needs one gallery image and at least one probe")
    gallery = np.concatenate([identity_features[:1] for identity_features in features], axis=0)
    probes = np.concatenate([identity_features[1:] for identity_features in features], axis=0)
    ground_truth = []
    for index, identity_features in enumerate(features):
        ground_truth.extend([index] * (len(identity_features) - 1))
    similarity = cosine_scores(probes, gallery)
    return OrderedDict(
        rank1=rank_n_accuracy(similarity, ground_truth, 1),
        rank5=rank_n_accuracy(similarity, ground_truth, 5),
    )
