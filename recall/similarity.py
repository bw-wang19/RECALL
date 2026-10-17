"""Representation similarities used to compute layer-wise merging weights."""

import numpy as np
import torch
import torch.nn.functional as F


def representation_similarity(source, target, method="rbf", length_scale=1.0):
    """Compare aligned samples; larger scores receive larger merging weights."""
    source, target = source.float(), target.float()
    if method == "rbf":
        distance_sq = (source - target).square().sum(dim=1)
        return torch.exp(-distance_sq / (2 * length_scale**2)).mean().item()
    if method == "cosine":
        return F.cosine_similarity(source, target, dim=1).mean().item()
    if method == "euclidean":
        return -(source - target).norm(dim=1).mean().item()
    if method in ("linear_cka", "kernel_cka"):
        source_gram, target_gram = source @ source.T, target @ target.T
        if method == "kernel_cka":
            def rbf(gram):
                diagonal = gram.diag()
                distance = (diagonal[:, None] + diagonal[None, :] - 2 * gram).clamp_min(0)
                bandwidth = distance[distance > 0].median()
                return torch.exp(-distance / (2 * bandwidth))
            source_gram, target_gram = rbf(source_gram), rbf(target_gram)
        def center(gram):
            return gram - gram.mean(0, keepdim=True) - gram.mean(1, keepdim=True) + gram.mean()
        source_gram, target_gram = center(source_gram), center(target_gram)
        return ((source_gram * target_gram).sum() / (source_gram.norm() * target_gram.norm())).item()
    if method == "mmd":
        # Original multi-kernel MMD, negated so smaller distances get larger weights.
        total = torch.cat((source, target))
        distance = torch.cdist(total, total).square()
        count = len(total)
        bandwidth = distance.sum() / (count * (count - 1)) / 4
        kernel = sum(torch.exp(-distance / (bandwidth * 2**i)) for i in range(5))
        n = len(source)
        return -(kernel[:n, :n].mean() + kernel[n:, n:].mean() - 2 * kernel[:n, n:].mean()).item()
    raise ValueError(f"Unknown similarity method: {method}")


def merging_weights(similarities):
    """Return [transformer blocks + head, models] weights.

    Hidden state 0 is the embedding output. Blocks use hidden states 1..N;
    the final normalization and LM head use uniform weights.
    """
    block_weights = torch.softmax(torch.as_tensor(similarities[:, 1:].T), dim=1).numpy()
    head_weights = np.full((1, similarities.shape[0]), 1 / similarities.shape[0])
    return np.concatenate((block_weights, head_weights), axis=0)
