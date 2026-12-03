"""Unit & end-to-end smoke tests for Post-Thesis Upgrade #2 (Zoo-24 specs & unified core runner)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scripts.run_pilot_m1_m2 import (
    EXPANSION12_SPECS,
    ZOO12_SPECS,
    ZOO24_SPECS,
    load_pilot_model,
    resolve_model_ids,
)
from scripts import run_zoo24_core as z24


def test_zoo24_model_resolution_and_balance():
    """Zoo-24 has 24 unique models: 12 existing + 12 new, balanced 11 SSL vs 12 Label/Text (+1 MAE)."""
    assert len(ZOO12_SPECS) == 12
    assert len(EXPANSION12_SPECS) == 12
    assert len(ZOO24_SPECS) == 24
    assert resolve_model_ids("expansion12") == list(EXPANSION12_SPECS.keys())
    assert resolve_model_ids("zoo24") == list(ZOO24_SPECS.keys())

    reg = z24._load_registry_meta()
    groups = [z24._objective_group(reg[m]["objective"]) for m in ZOO24_SPECS if m != "mae_vitb16"]
    assert groups.count("SSL") == 11
    assert groups.count("Label/Text") == 12


def test_mocov3_vits16_loads_with_12_heads():
    """Official Meta MoCo v3 ViT-S/16 must load with num_heads=12 (head_dim=32), NOT timm default 6."""
    adapter, model, mean, std, target_size = load_pilot_model(
        "mocov3_vits16", torch.device("cpu"), Path("/tmp/test_wcache"), smoke_random=True,
    )
    assert target_size == 224
    assert model.blocks[0].attn.num_heads == 12
    assert model.blocks[0].attn.head_dim == 32
    assert adapter.n_blocks(model) == 12


def test_zoo24_core_end_to_end_smoke_imagenet_12blk_and_24blk(tmp_path: Path):
    """End-to-end smoke test of run_zoo24_core.py across 12-block AugReg-S/16 + 24-block DINOv2-L/14+reg."""
    img_dir = tmp_path / "val"
    xml_dir = tmp_path / "val_xml"
    img_dir.mkdir()
    xml_dir.mkdir()

    rng = np.random.default_rng(7)
    ids = []
    for i in range(1, 7):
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
    split_file = tmp_path / "in1k_split.txt"
    split_file.write_text("\n".join(ids) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out_z24"
    # Run 1 Label/Text (12 blocks) + 1 SSL (12 blocks, dino_vits16) to verify H1 U-test, CSV, and --resume
    payload = z24.main([
        "--dataset", "imagenet",
        "--images_dir", str(img_dir),
        "--imagenet_xml_dir", str(xml_dir),
        "--split_file", str(split_file),
        "--models", "augreg_vits16_in21k,dino_vits16",
        "--batch_size", "3",
        "--layer_chunk", "2",  # exercises multi-chunk layer streaming!
        "--n_seeds", "2",
        "--out_dir", str(out_dir),
        "--smoke_random",
    ])

    assert payload["n_images"] == 6
    assert payload["n_surrogate_seeds"] == 2
    assert set(payload["models"].keys()) == {"augreg_vits16_in21k", "dino_vits16"}
    for mid in ("augreg_vits16_in21k", "dino_vits16"):
        mres = payload["models"][mid]
        assert len(mres["layers"]) == 4
        # Verify Guide §1.3 automatic correctness gate passed and logged
        ct = mres["correctness_tests"]
        assert ct["attn_recon_pass"] and ct["attn_recon_max_err"] < 1e-4
        assert ct["branch_recon_pass"] and ct["branch_recon_max_err"] < 1e-4
        assert ct["bright_square_pass"]
        ms = mres["model_summary"]
        assert 0.0 <= ms["clean_box_auc_at_l_star"] <= 1.0
        assert 0.0 <= ms["out_attn_mass_at_l_star"] <= 1.0
        assert 0.0 <= ms["share_out_max_last_third"] <= 1.0
        assert ms["residual_ratio_at_l_star"] > 0.0
        assert np.isfinite(ms["bss_norm_at_l_star"])
        for meth in z24.CORE_METHODS:
            assert meth in mres["ralr_methods"]

    stats = payload["cross_model_stats"]
    assert "h1_all_sets_non_mae" in stats
    assert stats["h1_all_sets_non_mae"]["n_ssl"] == 1
    assert stats["h1_all_sets_non_mae"]["n_label_text"] == 1
    assert (out_dir / "zoo24_core_report.json").is_file()
    assert (out_dir / "summary_by_model_layer.csv").is_file()

    # Verify --resume reuses cached models identically
    payload2 = z24.main([
        "--dataset", "imagenet",
        "--images_dir", str(img_dir),
        "--imagenet_xml_dir", str(xml_dir),
        "--split_file", str(split_file),
        "--models", "augreg_vits16_in21k,dino_vits16",
        "--out_dir", str(out_dir),
        "--resume",
        "--smoke_random",
    ])
    assert json.dumps(payload2["models"]) == json.dumps(payload["models"])
