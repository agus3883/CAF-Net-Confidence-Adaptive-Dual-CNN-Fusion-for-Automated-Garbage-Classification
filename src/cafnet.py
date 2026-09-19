"""Core CAF-Net confidence-adaptive fusion implementation."""

from __future__ import annotations
import numpy as np


def normalized_entropy(probabilities: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Return Shannon entropy normalized by log(number_of_classes)."""
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError("probabilities must have shape [n_samples, n_classes].")
    c = p.shape[1]
    h = -np.sum(p * np.log(p + eps), axis=1)
    return h / np.log(c)


def confidence_from_entropy(probabilities: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """CAF-Net confidence score: 1 - normalized predictive entropy."""
    h = normalized_entropy(probabilities, eps=eps)
    return np.clip(1.0 - h, 0.0, 1.0)


def adaptive_weights(
    p_mobile: np.ndarray,
    p_resnet: np.ndarray,
    eps: float = 1e-8,
):
    """Compute sample-specific CAF-Net weights for MobileNetV2 and ResNet50."""
    p_mobile = np.asarray(p_mobile, dtype=np.float64)
    p_resnet = np.asarray(p_resnet, dtype=np.float64)

    if p_mobile.shape != p_resnet.shape:
        raise ValueError("Expert probability matrices must have identical shapes.")

    s_mobile = confidence_from_entropy(p_mobile, eps=eps)
    s_resnet = confidence_from_entropy(p_resnet, eps=eps)

    denom = s_mobile + s_resnet + 2.0 * eps
    alpha_mobile = (s_mobile + eps) / denom
    alpha_resnet = (s_resnet + eps) / denom

    return alpha_mobile, alpha_resnet


def cafnet_fusion(
    p_mobile: np.ndarray,
    p_resnet: np.ndarray,
    eps: float = 1e-8,
):
    """Fuse MobileNetV2 and ResNet50 probabilities using CAF-Net."""
    alpha_mobile, alpha_resnet = adaptive_weights(
        p_mobile, p_resnet, eps=eps
    )

    fused = (
        alpha_mobile[:, None] * p_mobile
        + alpha_resnet[:, None] * p_resnet
    )

    return fused, alpha_mobile, alpha_resnet


def equal_probability_fusion(
    p_mobile: np.ndarray,
    p_resnet: np.ndarray,
) -> np.ndarray:
    """Non-adaptive 0.5/0.5 fusion baseline."""
    p_mobile = np.asarray(p_mobile, dtype=np.float64)
    p_resnet = np.asarray(p_resnet, dtype=np.float64)

    if p_mobile.shape != p_resnet.shape:
        raise ValueError("Expert probability matrices must have identical shapes.")

    return 0.5 * p_mobile + 0.5 * p_resnet
