"""Subset selection methods. Each returns (indices, weights); weights=None means uniform."""
import torch


def random_subset(n, budget, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(n, generator=g)[:budget], None


def top_k(scores, budget):
    """Degradation-first baseline: the sequences where the pruned student disagrees most with the teacher."""
    return scores.topk(budget).indices, None


def kmeans_nearest(X, budget, seed=0, iters=25):
    """Embedding k-means; keep the point nearest each centroid (unweighted, as in COLA-style curation)."""
    X = X.double()
    g = torch.Generator().manual_seed(seed)
    C = X[torch.randperm(len(X), generator=g)[:budget]].clone()
    for _ in range(iters):
        assign = torch.cdist(X, C).argmin(1)
        for k in range(budget):
            members = assign == k
            if members.any():
                C[k] = X[members].mean(0)
    assign = torch.cdist(X, C).argmin(1)
    chosen = []
    for k in range(budget):
        members = (assign == k).nonzero().flatten()
        if len(members):
            chosen.append(int(members[torch.cdist(X[members], C[k:k + 1]).argmin()]))
    chosen = list(dict.fromkeys(chosen))
    taken = set(chosen)
    chosen += [i for i in torch.randperm(len(X), generator=g).tolist() if i not in taken][:budget - len(chosen)]
    return torch.tensor(chosen), None


def facility_location(X, budget, point_weights=None):
    """CRAIG: greedily maximize F(S) = sum_i a_i * max_{j in S} (d_max - ||x_i - x_j||).

    a_i = 1 gives plain CRAIG. Setting a_i to the teacher-student KL of point i ("damage-weighted
    coverage") makes the subset cover where the pruned model is broken rather than the data
    distribution; F stays monotone submodular for any a_i >= 0, so greedy keeps its (1 - 1/e) bound.
    Returned weights = number of pool points whose closest selected point is j (cluster sizes)."""
    X = X.double()
    D = torch.cdist(X, X)
    S = D.max() - D
    a = torch.ones(len(X), dtype=S.dtype) if point_weights is None else point_weights.double().clamp(min=0)
    cur = torch.zeros(len(X), dtype=S.dtype)
    chosen = []
    for _ in range(budget):
        gains = (a[:, None] * (S - cur[:, None]).clamp(min=0)).sum(0)
        if chosen:
            gains[chosen] = -1
        j = int(gains.argmax())
        chosen.append(j)
        cur = torch.maximum(cur, S[:, j])
    idx = torch.tensor(chosen)
    weights = torch.bincount(S[:, idx].argmax(1), minlength=budget).float()
    return idx, weights


def gradient_error(G, idx, weights):
    """Relative error || sum_i g_i - sum_{j in S} w_j g_j || / || sum_i g_i ||  (the quantity CRAIG bounds).
    Uniform weights are scaled to n / |S| so every method estimates the same full-pool sum."""
    G = G.double()
    w = torch.full((len(idx),), len(G) / len(idx), dtype=G.dtype) if weights is None else weights.double()
    full = G.sum(0)
    return float((full - (w[:, None] * G[idx]).sum(0)).norm() / full.norm())
