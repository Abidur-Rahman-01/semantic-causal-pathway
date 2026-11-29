"""Multi-instance linear probe (MIL) for object presence from a set of visual tokens.

score(image, c) = pool_p(w_c . z_p) + b_c over the image's standardised tokens z_p, one weight
vector per category. Pooling is a temperature log-mean-exp, tau * log mean_p exp(s_p / tau), which
moves from mean pooling (tau -> inf, ``tau=None``) to max pooling (tau -> 0).

Training is full-batch L-BFGS on mean binary cross-entropy over the labelled (image, category) pairs
plus l2 * ||W||^2 (biases unpenalised). Tokens stay fp16, on the GPU when they fit or in pinned CPU
memory streamed in image chunks; they are widened to fp32 in row blocks and the gradient w.r.t. W is
formed explicitly (see ``MILProbe.fit``), so memory is the fp16 store plus one block. Features keep
their full dimensionality (no PCA), so the probe is not weakened to save compute.
"""
from __future__ import annotations

import numpy as np
import torch


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


FP16_MAX = float(np.finfo(np.float16).max)


def saturate_inf(tokens: np.ndarray, rows: int = 100_000) -> int:
    """Replace +-inf by +-FP16_MAX in place (a saturating fp16 cast) and return how many were replaced.

    Stages are stored in fp16. Qwen2.5-VL's merger input carries outlier channels near the fp16 limit (|x| up to
    ~6.5e4), so a bf16 value can overflow to inf when stored. NaN is never expected and raises.
    """
    count = 0
    for lo in range(0, len(tokens), rows):
        block = tokens[lo:lo + rows]
        if np.isnan(block).any():
            raise ValueError("Token store contains NaN")
        inf = np.isinf(block)
        if inf.any():
            count += int(inf.sum())
            np.clip(block, -FP16_MAX, FP16_MAX, out=block)
    return count


class TokenSet:
    """Ragged tokens [sum_n, D] with offsets [n_images + 1], chunked by images for streaming."""

    def __init__(self, tokens: np.ndarray, offsets: np.ndarray, chunk_tokens: int = 400_000,
                 resident_bytes: int = 0):
        """``resident_bytes``: keep the tokens on the GPU if they are at most this large (0 = never);
        otherwise they stay in pinned CPU memory and stream per chunk."""
        tokens = np.ascontiguousarray(tokens, dtype=np.float16)
        self.n_saturated = saturate_inf(tokens)
        self.tokens = torch.from_numpy(tokens)
        if torch.cuda.is_available():
            nbytes = self.tokens.numel() * 2
            self.tokens = self.tokens.cuda() if 0 < nbytes <= resident_bytes else self.tokens.pin_memory()
        self.offsets = np.asarray(offsets, dtype=np.int64)
        if self.offsets[0] != 0 or self.offsets[-1] != len(tokens) or np.any(np.diff(self.offsets) <= 0):
            raise ValueError("Offsets must start at 0, end at len(tokens) and give every image >= 1 token")
        self.n_images = len(self.offsets) - 1
        self.chunks, start = [], 0
        while start < self.n_images:  # image ranges of about chunk_tokens tokens
            stop = int(np.searchsorted(self.offsets, self.offsets[start] + chunk_tokens, side="right")) - 1
            stop = max(stop, start + 1)
            self.chunks.append((start, min(stop, self.n_images)))
            start = stop

    def chunk(self, i: int, device):
        """Tokens of chunk i as stored (fp16; callers widen to fp32 in row blocks, see ``project``)."""
        a, b = self.chunks[i]
        lo, hi = int(self.offsets[a]), int(self.offsets[b])
        x = self.tokens[lo:hi].to(device, non_blocking=True)
        segment = torch.from_numpy(np.repeat(np.arange(b - a), np.diff(self.offsets[a:b + 1]))).to(device)
        return a, b, x, segment

    def moments(self, device) -> tuple[torch.Tensor, torch.Tensor]:
        total, square, n = None, None, 0
        for i in range(len(self.chunks)):
            _, _, x, _ = self.chunk(i, device)
            for lo in range(0, len(x), BLOCK):
                block = x[lo:lo + BLOCK].double()
                s, q = block.sum(0), (block ** 2).sum(0)
                total, square = (s, q) if total is None else (total + s, square + q)
            n += len(x)
        mean = total / n
        std = (square / n - mean ** 2).clamp_min(0).sqrt()
        return mean.float(), std.float().clamp_min(1e-6)


BLOCK = 65_536  # rows widened to fp32 at a time; bounds the temporary to BLOCK * D * 4 bytes


def project(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, Wt: torch.Tensor) -> torch.Tensor:
    """((x - mean) / std) @ Wt in fp32 for fp16 rows x [T, D], widened BLOCK rows at a time."""
    out = torch.empty(x.shape[0], Wt.shape[1], device=x.device)
    for lo in range(0, x.shape[0], BLOCK):
        out[lo:lo + BLOCK] = ((x[lo:lo + BLOCK].float() - mean) / std) @ Wt
    return out


def project_grad(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
    """G.T @ ((x - mean) / std) in fp32, [C, D]: the gradient of ``project`` w.r.t. Wt.T given dL/dS = G."""
    out = torch.zeros(G.shape[1], x.shape[1], device=x.device)
    for lo in range(0, x.shape[0], BLOCK):
        out += G[lo:lo + BLOCK].T @ ((x[lo:lo + BLOCK].float() - mean) / std)
    return out


def pool(scores: torch.Tensor, segment: torch.Tensor, n: int, tau) -> torch.Tensor:
    """Per-image pooling of token scores [T, C] -> [n, C] (segment ids in [0, n))."""
    count = torch.zeros(n, device=scores.device).index_add_(0, segment, torch.ones_like(segment, dtype=torch.float))
    if tau is None:
        out = torch.zeros(n, scores.shape[1], device=scores.device).index_add_(0, segment, scores)
        return out / count[:, None]
    scaled = scores / tau
    index = segment[:, None].expand_as(scaled)
    peak = torch.full((n, scores.shape[1]), -torch.inf, device=scores.device).scatter_reduce(
        0, index, scaled, reduce="amax", include_self=True)
    peak = peak.detach()
    summed = torch.zeros(n, scores.shape[1], device=scores.device).index_add_(0, segment, torch.exp(scaled - peak[segment]))
    return tau * (peak + torch.log(summed / count[:, None]))


class MILProbe:
    def __init__(self, n_categories: int, tau=None, l2: float = 1e-3):
        self.C, self.tau, self.l2 = n_categories, tau, l2

    def fit(self, data: TokenSet, image: np.ndarray, category: np.ndarray, y: np.ndarray, max_iter: int = 150,
            moments=None, init: "MILProbe | None" = None) -> "MILProbe":
        """``init``: warm start from another probe's weights (same data; used along an L2 path)."""
        device = _device()
        self.mean, self.std = moments if moments is not None else data.moments(device)
        D = data.tokens.shape[1]
        W = (init.W.clone() if init is not None else torch.zeros(self.C, D, device=device)).requires_grad_(True)
        b = (init.b.clone() if init is not None else torch.zeros(self.C, device=device)).requires_grad_(True)
        image, category = np.asarray(image), np.asarray(category)
        target = torch.as_tensor(np.asarray(y, dtype=np.float32), device=device)
        pairs = []
        for i, (a, z) in enumerate(data.chunks):
            mask = (image >= a) & (image < z)
            pairs.append((np.flatnonzero(mask), torch.as_tensor(image[mask] - a, device=device),
                          torch.as_tensor(category[mask], device=device)))
        n_pairs = len(target)
        optimizer = torch.optim.LBFGS([W, b], lr=1.0, max_iter=max_iter, tolerance_grad=1e-6, tolerance_change=1e-9,
                                      history_size=20, line_search_fn="strong_wolfe")

        def closure():
            # Exact gradient without autograd through the tokens: S = Z W^T is formed under no_grad,
            # autograd runs only from S (T x C) to the loss, and dL/dW = (dL/dS)^T Z is accumulated block
            # by block. No fp32 copy of a chunk is kept alive, so memory stays at the fp16 store plus
            # BLOCK x D floats.
            optimizer.zero_grad()
            grad_W = torch.zeros_like(W)
            total = 0.0
            for i in range(len(data.chunks)):
                rows, local_image, local_cat = pairs[i]
                if len(rows) == 0:
                    continue
                a, z, x, segment = data.chunk(i, device)
                with torch.no_grad():
                    S = project(x, self.mean, self.std, W.detach().T)
                S.requires_grad_(True)
                logits = pool(S, segment, z - a, self.tau)[local_image, local_cat]
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits + b[local_cat], target[rows], reduction="sum") / n_pairs
                loss.backward()
                with torch.no_grad():
                    grad_W += project_grad(x, self.mean, self.std, S.grad)
                total += float(loss)
                del S, logits, loss, x
            with torch.no_grad():
                grad_W += 2 * self.l2 * W
                W.grad = grad_W
                if b.grad is None:
                    b.grad = torch.zeros_like(b)
                total += float(self.l2 * (W * W).sum())
            return torch.tensor(total)

        optimizer.step(closure)
        self.W, self.b = W.detach(), b.detach()
        return self

    @torch.no_grad()
    def image_scores(self, data: TokenSet) -> np.ndarray:
        """[n_images, C] pooled logits (bias included)."""
        out = np.zeros((data.n_images, self.C))
        for i in range(len(data.chunks)):
            a, z, x, segment = data.chunk(i, self.W.device)
            out[a:z] = (pool(project(x, self.mean, self.std, self.W.T), segment, z - a, self.tau) + self.b).cpu().numpy()
        return out

    def decision(self, data: TokenSet, image, category) -> np.ndarray:
        return self.image_scores(data)[np.asarray(image), np.asarray(category)]


def select_and_fit(train: TokenSet, train_pairs: tuple, dev: TokenSet, dev_pairs: tuple, n_categories: int,
                   taus, l2s, log=print) -> tuple[MILProbe, dict]:
    """Grid over (tau, l2) by dev AUROC; returns the best probe (refitting is unnecessary: train is fixed)."""
    from .rb_metrics import auroc
    device = _device()
    moments = train.moments(device)
    best, grid = None, []
    for tau in taus:
        previous = None
        for l2 in sorted(l2s, reverse=True):  # strongest penalty first; each fit warm-starts the next
            probe = MILProbe(n_categories, tau, l2).fit(train, *train_pairs, moments=moments, init=previous)
            previous = probe
            score = 100 * auroc(probe.decision(dev, dev_pairs[0], dev_pairs[1]), dev_pairs[2])
            grid.append({"tau": tau, "l2": l2, "dev_auroc": score})
            log(f"  tau={tau} l2={l2}: dev AUROC {score:.2f}")
            if best is None or score > best[1]:
                best = (probe, score)
    probe = best[0]
    return probe, {"tau": probe.tau, "l2": probe.l2, "dev_auroc": best[1], "grid": grid}
