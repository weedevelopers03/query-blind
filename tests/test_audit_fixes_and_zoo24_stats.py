"""Regression tests for OpenResearch audit fixes and Guide §10.2–§10.3 statistical upgrades."""
from __future__ import annotations

import inspect
import numpy as np
import torch

from interventions import i1_i2
from measures import qii, similarity
from ralr import readout as R
from scripts import run_deit3_i1_s4_mass_shift as a2_mod
from scripts import run_m4_c1_rand_zoo12 as m4_rand_mod
from stats import confirmatory as C


def test_a2_mass_shift_nanmean_handles_fullframe_boxes():
    rng = np.random.default_rng(0)
    I, N = 12, 16
    a_true = rng.dirichlet(np.ones(N), size=I)
    a_s4 = np.stack([rng.dirichlet(np.ones(N), size=I) for _ in range(3)], axis=0)
    fg = np.zeros((I, N), dtype=bool)
    fg[:, :6] = True
    out = np.zeros((I, N), dtype=bool)
    out[:, -1] = True
    contrib = rng.uniform(0.1, 1.0, size=(I, N))

    # Image 0 has a full-frame mask -> box_auc_torch returns NaN for image 0
    gt_masks = [np.zeros((32, 32), dtype=np.uint8) for _ in range(I)]
    gt_masks[0][:, :] = 1  # full-frame => NaN AUC
    for i in range(1, I):
        gt_masks[i][4:20, 4:20] = 1

    res = a2_mod.analyze_attention_mass_shift(
        a_true, a_s4, fg, out, contrib,
        gt_pixel_masks=gt_masks, grid=(4, 4), target_size=32, seed=0,
    )
    auc = res["box_auc_check"]
    assert np.isfinite(auc["clean_box_auc"]), "clean_box_auc must use nanmean (not NaN on full-frame masks)"
    assert np.isfinite(auc["s4_box_auc"]), "s4_box_auc must use nanmean (not NaN on full-frame masks)"
    assert abs((auc["s4_box_auc"] - auc["clean_box_auc"]) - auc["delta_box_auc"]) < 0.01


def test_i1_surrogates_both_modes_consistent_and_norm_matched():
    rng = np.random.default_rng(7)
    I, H, N, d_h = 20, 4, 16, 12
    q_g = rng.standard_normal((I, H, d_h)).astype(np.float32)
    q_p = rng.standard_normal((I, H, N, d_h)).astype(np.float32)
    pca = qii.fit_query_pca(q_g, k=6)
    norms = np.linalg.norm(q_g.astype(np.float64), axis=-1)

    for fam in ("S1", "S2", "S3", "S4"):
        out_i1 = i1_i2.sample_surrogate_queries_batch(fam, q_g, pca, seed=0, mode="i1_protocol")
        assert out_i1.shape == q_g.shape
        if fam in ("S1", "S4"):
            np.testing.assert_allclose(np.linalg.norm(out_i1, axis=-1), norms, rtol=1e-4, atol=1e-4)

    for fam in ("S1", "S2", "S3", "S4"):
        out_m1 = i1_i2.sample_surrogate_queries_batch(
            fam, q_g, pca, seed=0, mode="m1_exact", q_patches_all=q_p,
        )
        assert out_m1.shape == q_g.shape
        if fam in ("S1", "S4"):
            np.testing.assert_allclose(np.linalg.norm(out_m1, axis=-1), norms, rtol=1e-4, atol=1e-4)


def test_ralr_low_batch_matches_single_image_step7():
    rng = np.random.default_rng(11)
    B, H, N, d_h = 3, 4, 36, 8
    ca = rng.dirichlet(np.ones(N), size=(B, H)).astype(np.float32)
    wh = rng.uniform(0.5, 2.0, size=(B, H)).astype(np.float32)
    pn = rng.uniform(1.0, 2.0, size=(B, N)).astype(np.float32)
    pn[:, 0] = 25.0  # clear outlier
    kp = rng.standard_normal((B, H, N, d_h)).astype(np.float32)
    cp = rng.uniform(0.1, 1.0, size=(B, N)).astype(np.float32)

    batch_out = R.compute_ralr_low_batch(
        torch.from_numpy(ca),
        torch.from_numpy(wh),
        torch.from_numpy(pn),
        torch.from_numpy(kp),
        patch_contrib_lstar=torch.from_numpy(cp),
        seed=0,
    ).numpy()
    assert batch_out.shape == (B, N)
    assert np.all(np.isfinite(batch_out))
    # Outlier token 0 must be zeroed out in every image
    assert np.allclose(batch_out[:, 0], 0.0, atol=1e-6)
    # Row sums should be 1.0 after per-head renormalization + normalized head weighting
    np.testing.assert_allclose(batch_out.sum(axis=1), np.ones(B), rtol=1e-5, atol=1e-5)


def test_m4_c1_rand_script_uses_valid_r3_kwarg():
    src = inspect.getsource(m4_rand_mod.main)
    assert "patches_per_image=" in src
    assert "n_sample=" not in src
    idx = similarity.sample_r3_patch_indices(10, n_patches=196, patches_per_image=8, seed=0)
    assert idx.shape == (10, 8)


def test_bca_ci_vif_and_multilayer_lmm():
    rng = np.random.default_rng(42)
    x = rng.exponential(scale=2.0, size=60)
    bca = C.bootstrap_bca_ci(x, n_boot=1000, alpha=0.05, seed=0)
    assert bca["ci_bca"][0] < bca["estimate"] < bca["ci_bca"][1]
    assert np.isfinite(bca["z0"]) and np.isfinite(bca["accel"])

    # Exact collinearity -> VIF = inf; orthogonal predictors -> VIF ~ 1
    z1 = rng.standard_normal(50)
    z2 = rng.standard_normal(50)
    X_col = np.column_stack([z1, z2, 14.0 * z1])
    v_col = C.compute_vif(X_col, ["a", "b", "c"])
    assert not np.isfinite(v_col["vif"]["a"]) and not np.isfinite(v_col["vif"]["c"])
    assert set(v_col["high_vif_gt10"]) == {"a", "c"}

    v_ok = C.compute_vif(np.column_stack([z1, z2]), ["a", "b"])
    assert v_ok["max_vif"] < 2.0 and v_ok["high_vif_gt10"] == []

    # Synthetic multi-layer LMM recovery
    panel = []
    for fam_i in range(6):
        is_lt = 1.0 if fam_i >= 3 else 0.0
        fam_eff = rng.normal(0, 0.02)
        for m_j in range(2):
            mid = f"fam{fam_i}_m{m_j}"
            mod_eff = rng.normal(0, 0.01)
            log_p = 1.3 + 0.5 * m_j
            for lf in (0.75, 0.83, 0.92, 1.0):
                y = 0.80 - 0.15 * is_lt + 0.05 * lf + fam_eff + mod_eff + rng.normal(0, 0.01)
                panel.append({
                    "model_id": mid,
                    "model_family": f"fam{fam_i}",
                    "group": "label+text" if is_lt else "SSL",
                    "is_label_text": is_lt,
                    "log10_params": log_p,
                    "layer_frac": lf,
                    "patch_size": 16.0 if fam_i % 2 == 0 else 14.0,
                    "log10_samples_seen_m": 2.0 + 0.3 * fam_i,
                    "has_registers": 1.0 if m_j == 1 and fam_i == 1 else 0.0,
                    "y_metric": y,
                })
    lmm = C.fit_multilayer_confound_lmm(
        panel,
        outcome_key="y_metric",
        predictor_cols=["is_label_text", "log10_params", "layer_frac", "patch_size", "log10_samples_seen_m", "has_registers"],
    )
    assert lmm["status"] == "IDENTIFIABLE_REML_LMM"
    beta_lt = lmm["fixed_effects"]["is_label_text"]["beta"]
    assert -0.22 < beta_lt < -0.08
    assert lmm["fixed_effects"]["is_label_text"]["p_t_conservative"] < 0.05
