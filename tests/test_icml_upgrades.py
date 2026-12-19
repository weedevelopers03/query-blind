"""Offline unit & end-to-end smoke tests for ICML 2027 upgrades:
  (a) Within-scale IN-1K-only LMM check in run_zoo24_confound_stats.py
  (b) 4th CLIP checkpoint (dfn_clip_vitb16) in A2 (i1_protocol & m1_exact) + Zoo-24 core
  (c) Modern 2025 encoders: SigLIP 2 (MAP-head) & DINOv3 (post-RoPE + 4 registers) in run_zoo24_core.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scripts import run_deit3_i1_s4_mass_shift as a2
from scripts import run_zoo24_core as z24
from scripts.run_pilot_m1_m2 import ALL_MODEL_SPECS, ICML_EXPANSION_SPECS, ZOO24_SPECS, resolve_model_ids


def _make_fake_imagenet(tmp_path: Path, n: int = 6):
    img_dir = tmp_path / "val"
    xml_dir = tmp_path / "val_xml"
    img_dir.mkdir()
    xml_dir.mkdir()
    rng = np.random.default_rng(11)
    ids = []
    for i in range(1, n + 1):
        img_id = f"ILSVRC2012_val_{i:08d}"
        ids.append(img_id)
        arr = rng.integers(0, 255, size=(180, 220, 3), dtype=np.uint8)
        Image.fromarray(arr).save(img_dir / f"{img_id}.JPEG")
        (xml_dir / f"{img_id}.xml").write_text(
            """<annotation>
                <size><width>220</width><height>180</height><depth>3</depth></size>
                <object><name>n01440764</name><bndbox>
                    <xmin>50</xmin><ymin>40</ymin><xmax>170</xmax><ymax>140</ymax>
                </bndbox></object>
            </annotation>""",
            encoding="utf-8",
        )
    split_file = tmp_path / "split.txt"
    split_file.write_text("\n".join(ids) + "\n", encoding="utf-8")
    return img_dir, xml_dir, split_file


def test_icml_expansion_registry_and_resolution():
    assert len(ZOO24_SPECS) == 24
    assert set(ICML_EXPANSION_SPECS.keys()) == {"dfn_clip_vitb16", "siglip2_vitb16", "dinov3_vits16", "dinov3_vitb16"}
    assert resolve_model_ids("icml_expansion") == list(ICML_EXPANSION_SPECS.keys())
    assert "dfn_clip_vitb16" in a2.EXTENDED_A2_9_MODELS
    assert len(a2.EXTENDED_A2_9_MODELS) == 9
    reg = z24._load_registry_meta()
    for mid in ICML_EXPANSION_SPECS:
        assert mid in reg, f"{mid} missing from checkpoints.yaml"
    # DFN-CLIP must have verified compute covariates for confound LMM
    dfn = reg["dfn_clip_vitb16"]
    assert dfn["params_m"] > 0 and dfn["pretrain_images_m"] == 2000 and dfn["epochs"] == 6.4 and not dfn.get("verify")


def test_dfn_clip_a2_both_surrogate_modes_smoke(tmp_path: Path):
    img_dir, xml_dir, split_file = _make_fake_imagenet(tmp_path, n=6)
    for mode in ("i1_protocol", "m1_exact"):
        out_dir = tmp_path / f"a2_{mode}"
        payload = a2.main([
            "--images_dir", str(img_dir),
            "--imagenet_xml_dir", str(xml_dir),
            "--split_file", str(split_file),
            "--models", "dfn_clip_vitb16",
            "--surrogate_mode", mode,
            "--batch_size", "3",
            "--out_dir", str(out_dir),
            "--smoke_random",
        ])
        assert payload["surrogate_mode"] == mode
        rec = payload["models"]["dfn_clip_vitb16"]
        assert rec["max_mass_conservation_err"] < 1e-5
        assert np.isfinite(rec["box_auc_check"]["clean_box_auc"])
        assert np.isfinite(rec["box_auc_check"]["delta_box_auc"])


def test_siglip2_map_head_and_dinov3_hf_end_to_end_smoke(tmp_path: Path):
    """End-to-end smoke of run_zoo24_core.py on SigLIP 2 (MAP-head) and DINOv3 (post-RoPE + 4 registers)."""
    img_dir, xml_dir, split_file = _make_fake_imagenet(tmp_path, n=6)
    out_dir = tmp_path / "icml_modern"
    payload = z24.main([
        "--dataset", "imagenet",
        "--images_dir", str(img_dir),
        "--imagenet_xml_dir", str(xml_dir),
        "--split_file", str(split_file),
        "--models", "dfn_clip_vitb16,siglip2_vitb16,dinov3_vits16",
        "--batch_size", "3",
        "--n_seeds", "2",
        "--out_dir", str(out_dir),
        "--smoke_random",
    ])
    assert set(payload["models"].keys()) == {"dfn_clip_vitb16", "siglip2_vitb16", "dinov3_vits16"}
    for mid in ("dfn_clip_vitb16", "siglip2_vitb16", "dinov3_vits16"):
        mres = payload["models"][mid]
        ct = mres["correctness_tests"]
        assert ct["attn_recon_pass"] and ct["attn_recon_max_err"] < 1e-4
        assert ct["branch_recon_pass"] and ct["branch_recon_max_err"] < 1e-4
        assert ct["bright_square_pass"]
        ms = mres["model_summary"]
        assert np.isfinite(ms["clean_box_auc_at_l_star"])
        if mid == "siglip2_vitb16":
            # MAP-head fixed probe: S2/S4 are structurally N/A (None/NaN), while S1 & S3 are finite
            lstar_rec = mres["layers"][str(ms["l_star"])]
            assert np.isfinite(lstar_rec["qii_s1"]) and np.isfinite(lstar_rec["qii_s3"])
        else:
            assert np.isfinite(ms["qii_s4_at_l_star"])
        assert np.isfinite(ms["omega2_key_at_l_star"])
        assert np.isfinite(ms["out_attn_mass_at_l_star"])
        for meth in z24.CORE_METHODS:
            assert meth in mres["ralr_methods"]
    # Verify DINOv3 verified 4 register tokens
    assert payload["models"]["dinov3_vits16"]["correctness_tests"]["n_registers_verified"] == 4
    # Verify strict RFC 8259 JSON serialization
    raw = (out_dir / "zoo24_core_report.json").read_text()
    json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
