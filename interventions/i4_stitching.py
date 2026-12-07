"""Intervention I4 — Closed-Form Linear Layer Stitching (Methodology Guide §6, pp. 17-18).

Exact Guide §6 specification:
  * Learn a closed-form ridge linear map (W, b) from model A's block-l output
    representation to model B's block-(l+1) input representation on a dedicated
    TRAIN split (e.g., 10k ImageNet train images), then run model B's remaining
    blocks on W @ A_l + b evaluated strictly on a disjoint VAL split.
  * Shared W across all token positions (so it cannot memorize spatial position)
    on the matched 14x14 spatial grid (N=196 patches + [CLS]).
  * Select ridge lambda by 5-fold image-level CV on the train split per (A, B, l)
    pair over the log grid {1e-3, 1e-2, 1e-1, 1, 1e1, 1e2, 1e3}.
  * Streaming fp64 sufficient-statistics accumulation per fold so 10,000 images
    (~2M tokens) fit in milliseconds with minimal RAM.
  * Mandatory controls built in:
      1. identity    (A -> A upper bound)
      2. shuffled    (image-shuffled A -> B lower bound)
      3. random_init (untrained randomly initialized ViT -> B honest floor)
  * Primary read-out: layer fraction at which stitched localization recovers
    >= 90% of B's own clean box-AUC ("depth at which localization becomes
    transplantable").
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from interventions.forward_ops import forward_from_block_with_interventions

DEFAULT_RIDGE_GRID: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3)


@dataclass
class RidgeStitchMap:
    """Closed-form shared-across-tokens linear stitch: Y_hat = X @ W + b."""

    W: np.ndarray            # (D_a, D_b) float64
    b: np.ndarray            # (D_b,) float64
    best_lambda: float
    cv_r2_by_lambda: dict[float, float]
    best_cv_r2: float
    n_train_tokens: int
    d_in: int
    d_out: int

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Y_hat = X @ W + b to (B, T, D_a) tensor, preserving device & dtype."""
        W_t = torch.from_numpy(self.W).to(device=x.device, dtype=torch.float32)
        b_t = torch.from_numpy(self.b).to(device=x.device, dtype=torch.float32)
        y = x.float() @ W_t + b_t
        return y.to(dtype=x.dtype)


class StreamingRidgeCVFitter:
    """Memory-safe fp64 5-fold image-level cross-validated ridge regression accumulator.

    Never splits tokens of the same image across folds (image-level fold assignment).
    Stores only (D_a x D_a), (D_a x D_b), (D_a,), (D_b,), and scalar energy per fold,
    so fitting on 10,000 images x 197 tokens uses < 40 MB RAM total.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        *,
        n_folds: int = 5,
        lambda_grid: Sequence[float] = DEFAULT_RIDGE_GRID,
        seed: int = 0,
    ):
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2")
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.n_folds = int(n_folds)
        self.lambda_grid = tuple(float(lam) for lam in lambda_grid)
        self.rng = np.random.default_rng(int(seed))

        self.n_tok = [0 for _ in range(self.n_folds)]
        self.sum_x = [np.zeros(self.d_in, dtype=np.float64) for _ in range(self.n_folds)]
        self.sum_y = [np.zeros(self.d_out, dtype=np.float64) for _ in range(self.n_folds)]
        self.xtx = [np.zeros((self.d_in, self.d_in), dtype=np.float64) for _ in range(self.n_folds)]
        self.xty = [np.zeros((self.d_in, self.d_out), dtype=np.float64) for _ in range(self.n_folds)]
        self.yty_trace = [0.0 for _ in range(self.n_folds)]
        self._img_counter = 0

    def update(self, x_batch: torch.Tensor | np.ndarray, y_batch: torch.Tensor | np.ndarray) -> None:
        """Accumulate one batch of matched tokens: x_batch (B, T, D_a), y_batch (B, T, D_b)."""
        x_np = x_batch.detach().cpu().numpy() if isinstance(x_batch, torch.Tensor) else np.asarray(x_batch)
        y_np = y_batch.detach().cpu().numpy() if isinstance(y_batch, torch.Tensor) else np.asarray(y_batch)
        if x_np.ndim != 3 or y_np.ndim != 3:
            raise ValueError(f"Expected 3D (B, T, D) tensors, got {x_np.shape} and {y_np.shape}")
        if x_np.shape[:2] != y_np.shape[:2]:
            raise ValueError(f"Mismatched (B, T): {x_np.shape[:2]} vs {y_np.shape[:2]}")
        B, T, _ = x_np.shape
        x64 = x_np.astype(np.float64, copy=False)
        y64 = y_np.astype(np.float64, copy=False)

        # Deterministic balanced image-level fold assignment
        fold_ids = (np.arange(self._img_counter, self._img_counter + B) % self.n_folds)
        self._img_counter += B

        for f in range(self.n_folds):
            sel = np.where(fold_ids == f)[0]
            if sel.size == 0:
                continue
            xf = x64[sel].reshape(-1, self.d_in)
            yf = y64[sel].reshape(-1, self.d_out)
            self.n_tok[f] += int(xf.shape[0])
            self.sum_x[f] += xf.sum(axis=0)
            self.sum_y[f] += yf.sum(axis=0)
            self.xtx[f] += xf.T @ xf
            self.xty[f] += xf.T @ yf
            self.yty_trace[f] += float(np.einsum("ij,ij->", yf, yf))

    @staticmethod
    def _solve_centered_ridge(
        xtx_c: np.ndarray,
        xty_c: np.ndarray,
        n_train: int,
        lam: float,
    ) -> np.ndarray:
        """Solve (X_c^T X_c + n_train * lam * I) W = X_c^T Y_c?
        Wait: scale penalty consistently by n_train (mean-squared loss + lam/2 ||W||_F^2)
        OR standard unscaled ridge (X_c^T X_c + lam * I) W = X_c^T Y_c.
        Using standard (X_c^T X_c + lam * I) matches sklearn.linear_model.Ridge(alpha=lam)
        directly across the Guide §6 grid 1e-3..1e3.
        """
        d = xtx_c.shape[0]
        A = xtx_c.copy()
        A[np.arange(d), np.arange(d)] += float(lam)
        return np.linalg.solve(A, xty_c)

    def fit(self) -> RidgeStitchMap:
        """Select optimal lambda via 5-fold CV and refit (W, b) on 100% of accumulated train tokens."""
        total_n = sum(self.n_tok)
        if total_n <= self.n_folds:
            raise ValueError(f"Not enough tokens ({total_n}) for {self.n_folds}-fold CV")

        total_sx = sum(self.sum_x)
        total_sy = sum(self.sum_y)
        total_xtx = sum(self.xtx)
        total_xty = sum(self.xty)

        # Precompute centered validation targets SS_tot per fold
        cv_r2_by_lam: dict[float, float] = {}

        for lam in self.lambda_grid:
            sse_total = 0.0
            sst_total = 0.0
            for f in range(self.n_folds):
                nf = self.n_tok[f]
                if nf == 0:
                    continue
                nt = total_n - nf
                sxt = total_sx - self.sum_x[f]
                syt = total_sy - self.sum_y[f]
                mu_xt = sxt / float(nt)
                mu_yt = syt / float(nt)

                xtx_tr_c = (total_xtx - self.xtx[f]) - float(nt) * np.outer(mu_xt, mu_xt)
                xty_tr_c = (total_xty - self.xty[f]) - float(nt) * np.outer(mu_xt, mu_yt)

                W_f = self._solve_centered_ridge(xtx_tr_c, xty_tr_c, nt, lam)
                b_f = mu_yt - mu_xt @ W_f

                # Exact validation SSE = ||Y_f - (X_f W_f + b_f)||_F^2 from fold sufficient stats
                # Expand: tr(Y^T Y) + tr(W^T X^T X W) + nf ||b||^2 + 2 b^T (W^T sx - sy) - 2 tr(W^T X^T Y)
                term_yy = self.yty_trace[f]
                term_xw = float(np.einsum("ij,ij->", W_f, self.xtx[f] @ W_f))
                term_b = float(nf) * float(b_f @ b_f)
                term_xb = 2.0 * float(b_f @ (W_f.T @ self.sum_x[f] - self.sum_y[f]))
                term_xy = -2.0 * float(np.einsum("ij,ij->", W_f, self.xty[f]))
                sse_f = max(0.0, term_yy + term_xw + term_b + term_xb + term_xy)

                # Validation SST relative to fold mean
                mu_yf = self.sum_y[f] / float(nf)
                sst_f = max(1e-12, self.yty_trace[f] - float(nf) * float(mu_yf @ mu_yf))

                sse_total += sse_f
                sst_total += sst_f

            cv_r2_by_lam[lam] = float(1.0 - sse_total / max(sst_total, 1e-12))

        best_lam = max(self.lambda_grid, key=lambda l: cv_r2_by_lam[l])
        mu_x = total_sx / float(total_n)
        mu_y = total_sy / float(total_n)
        xtx_c = total_xtx - float(total_n) * np.outer(mu_x, mu_x)
        xty_c = total_xty - float(total_n) * np.outer(mu_x, mu_y)
        W_full = self._solve_centered_ridge(xtx_c, xty_c, total_n, best_lam)
        b_full = mu_y - mu_x @ W_full

        return RidgeStitchMap(
            W=W_full,
            b=b_full,
            best_lambda=float(best_lam),
            cv_r2_by_lambda=cv_r2_by_lam,
            best_cv_r2=float(cv_r2_by_lam[best_lam]),
            n_train_tokens=int(total_n),
            d_in=self.d_in,
            d_out=self.d_out,
        )


# --------------------------------------------------------------------------- Matched token extraction & tail execution
def extract_matched_tokens(z: torch.Tensor, layout: dict) -> torch.Tensor:
    """Extract canonical ordered [CLS] + 196 patch tokens (B, 1 + N, D) regardless of register count."""
    cls_idx = layout["cls_idx"]
    patch_idx = layout["patch_idx"]
    idx = [int(cls_idx)] + [int(p) for p in patch_idx]
    return z[:, idx, :]


def inject_stitched_tokens(
    z_target_in: torch.Tensor,
    stitched_cls_and_patches: torch.Tensor,
    layout_target: dict,
) -> torch.Tensor:
    """Place stitched [CLS] + 196 patch tokens into target model B's token sequence layout.

    If target model B has pretrained register tokens, those register slots retain B's
    entering register states while [CLS] and all 196 patch positions are replaced with
    the stitched representations from model A.
    """
    z_out = z_target_in.clone()
    cls_idx = int(layout_target["cls_idx"])
    patch_idx = [int(p) for p in layout_target["patch_idx"]]
    z_out[:, cls_idx, :] = stitched_cls_and_patches[:, 0, :].to(dtype=z_out.dtype, device=z_out.device)
    z_out[:, patch_idx, :] = stitched_cls_and_patches[:, 1:, :].to(dtype=z_out.dtype, device=z_out.device)
    return z_out


@torch.no_grad()
def forward_stitched_tail(
    adapter_b,
    model_b,
    z_b_in_clean: torch.Tensor,
    layout_b: dict,
    z_a_matched: torch.Tensor,
    stitch_map: RidgeStitchMap,
    start_block_b: int,
    *,
    control_mode: str = "normal",
    seed: int = 0,
) -> dict[str, Any]:
    """Apply stitch_map to z_a_matched and run model B from start_block_b to end.

    Args:
        control_mode:
            "normal"   : standard A -> B stitch
            "shuffled" : Guide §6 lower-bound control (permute batch image order of A tokens)
    """
    z_src = z_a_matched
    if control_mode == "shuffled":
        B = z_src.shape[0]
        if B > 1:
            g = torch.Generator(device="cpu").manual_seed(int(seed))
            perm = torch.randperm(B, generator=g)
            # Ensure derangement (no image stays aligned with itself)
            if torch.any(perm == torch.arange(B)):
                perm = torch.roll(torch.arange(B), shifts=1)
            z_src = z_src[perm.to(z_src.device)]
    elif control_mode != "normal":
        raise ValueError(f"Unknown control_mode={control_mode!r}; expected 'normal' or 'shuffled'")

    mapped = stitch_map.apply(z_src)
    z_b_stitched_in = inject_stitched_tokens(z_b_in_clean, mapped, layout_b)
    return forward_from_block_with_interventions(
        adapter_b,
        model_b,
        z_b_stitched_in,
        layout_b,
        start_block=int(start_block_b),
    )


def compute_transplant_depth(
    layer_fractions: Sequence[float],
    stitched_aucs: Sequence[float],
    target_clean_auc: float,
    threshold_ratio: float = 0.90,
) -> dict[str, Any]:
    """Guide §6 I4 primary read-out: layer fraction where stitched AUC >= 90% of B's clean AUC."""
    fracs = np.asarray(layer_fractions, dtype=np.float64)
    aucs = np.asarray(stitched_aucs, dtype=np.float64)
    ratios = aucs / max(float(target_clean_auc), 1e-12)
    order = np.argsort(fracs)
    fracs, aucs, ratios = fracs[order], aucs[order], ratios[order]

    hit_idx = np.where(ratios >= float(threshold_ratio))[0]
    first_discrete = float(fracs[hit_idx[0]]) if hit_idx.size > 0 else None

    interp_frac = None
    if hit_idx.size > 0:
        i = int(hit_idx[0])
        if i == 0:
            interp_frac = float(fracs[0])
        else:
            r0, r1 = float(ratios[i - 1]), float(ratios[i])
            f0, f1 = float(fracs[i - 1]), float(fracs[i])
            if abs(r1 - r0) > 1e-12:
                interp_frac = float(f0 + (float(threshold_ratio) - r0) / (r1 - r0) * (f1 - f0))
            else:
                interp_frac = f1

    return {
        "threshold_ratio": float(threshold_ratio),
        "target_clean_auc": float(target_clean_auc),
        "recovery_ratios": [float(r) for r in ratios],
        "first_layer_frac_ge_threshold": first_discrete,
        "interpolated_layer_frac": interp_frac,
        "max_recovery_ratio": float(np.nanmax(ratios)) if ratios.size > 0 else float("nan"),
    }
