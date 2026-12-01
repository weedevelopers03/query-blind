"""Unit & end-to-end smoke tests for self-contained LOST, TokenCut, and dual-track VOC07 runner."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import timm
import torch
from PIL import Image

from adapters.pos_embed_interp import LABEL_DINO, interpolation_path
from eval import metrics as M
from ralr import discovery as D
from scripts import run_voc07_discovery as voc_runner


def _synthetic_fg_bg_keys(gh: int, gw: int, fg_slice: tuple[slice, slice], dim: int = 32, seed: int = 0) -> np.ndarray:
    """Create negatively correlated FG vs BG patch keys with small noise (matching LOST A>0 / TokenCut S>0.2)."""
    rng = np.random.default_rng(seed)
    fg_proto = np.zeros(dim, dtype=np.float64)
    fg_proto[0] = 1.0
    bg_proto = np.zeros(dim, dtype=np.float64)
    bg_proto[0] = -1.0

    grid = np.zeros((gh, gw, dim), dtype=np.float64)
    grid[:, :] = bg_proto
    grid[fg_slice[0], fg_slice[1]] = fg_proto
    grid += 0.05 * rng.standard_normal((gh, gw, dim))
    return grid.reshape(gh * gw, dim)


def test_lost_box_exact_recovery_and_unpadded_clipping():
    """LOST recovers exact synthetic FG rectangle and clips strictly to UNPADDED (orig_w, orig_h)."""
    gh, gw, ps = 10, 12, 16
    # Unpadded frame cuts inside the last patch row (150 < 160) and last patch col (182 < 192)
    orig_h, orig_w = 150, 182
    keys = _synthetic_fg_bg_keys(gh, gw, (slice(6, 10), slice(8, 12)), seed=1)

    res = D.lost_box_from_keys(keys, (gh, gw), patch_size=ps, orig_hw=(orig_h, orig_w), k_patches=40)
    box = res["box_xyxy"]
    # Unclipped would be (128, 96, 192, 160); clipped MUST be (128, 96, 182, 150)
    assert box == (128.0, 96.0, 182.0, 150.0)
    assert box[2] <= orig_w and box[3] <= orig_h
    assert res["bipartition"].shape == (gh, gw)


def test_tokencut_box_exact_recovery_and_eigh_equivalence():
    """TokenCut recovers exact synthetic FG box and subset_by_index=[0, 1] matches full np.linalg.eigh to <1e-10."""
    gh, gw, ps = 10, 12, 16
    orig_h, orig_w = 155, 188
    keys = _synthetic_fg_bg_keys(gh, gw, (slice(2, 6), slice(3, 8)), seed=2)

    res = D.tokencut_box_from_keys(keys, (gh, gw), patch_size=ps, orig_hw=(orig_h, orig_w))
    assert res["box_xyxy"] == (48.0, 32.0, 128.0, 96.0)

    # Verify fast subset_by_index=[0, 1] matches full np.linalg.eigh Fiedler vector up to global sign
    Xn = keys / np.maximum(np.linalg.norm(keys, axis=1, keepdims=True), 1e-12)
    S = Xn @ Xn.T
    W = np.where(S > 0.2, 1.0, 1e-5)
    np.fill_diagonal(W, 1.0)
    d_inv_sqrt = 1.0 / np.sqrt(W.sum(axis=1))
    L_sym = np.eye(keys.shape[0]) - (d_inv_sqrt[:, None] * W) * d_inv_sqrt[None, :]
    L_sym = 0.5 * (L_sym + L_sym.T)
    _, full_evecs = np.linalg.eigh(L_sym)
    y_full = d_inv_sqrt * full_evecs[:, 1]
    y_fast = res["eigvec"]
    diff_pos = np.max(np.abs(y_fast - y_full))
    diff_neg = np.max(np.abs(y_fast + y_full))
    assert min(diff_pos, diff_neg) < 1e-10


def test_voc_xml_parsing_and_multi_object_corloc(tmp_path: Path):
    """VOC 1-based XML shifts xmin/ymin by -1 and CorLoc matches against ANY GT box."""
    xml_path = tmp_path / "000001.xml"
    xml_path.write_text(
        """<annotation>
            <size><width>500</width><height>375</height><depth>3</depth></size>
            <object><name>dog</name><bndbox><xmin>11</xmin><ymin>21</ymin><xmax>110</xmax><ymax>120</ymax></bndbox></object>
            <object><name>cat</name><bndbox><xmin>201</xmin><ymin>151</ymin><xmax>300</xmax><ymax>250</ymax></bndbox></object>
        </annotation>""",
        encoding="utf-8",
    )
    boxes, w, h = D.parse_voc_xml(xml_path)
    assert (w, h) == (500, 375)
    assert boxes.shape == (2, 4)
    np.testing.assert_allclose(boxes[0], [10.0, 20.0, 110.0, 120.0])
    np.testing.assert_allclose(boxes[1], [200.0, 150.0, 300.0, 250.0])
    assert M.max_iou_any_box((200.0, 150.0, 300.0, 250.0), boxes) == pytest.approx(1.0)


def test_openclip_dynamic_pe_interpolation_and_dino_pos_embed():
    """OpenCLIP PE interpolator handles non-square grids; bind_dino_pos_embed passes LABEL_DINO check."""
    pe = torch.randn(1 + 196, 64)
    # Identity on native 14x14
    same = D.interpolate_openclip_pos_embed(pe, (14, 14))
    assert torch.equal(same, pe)
    # Non-square 20x28 -> 1 + 560 tokens, [CLS] PE preserved identically
    resized = D.interpolate_openclip_pos_embed(pe, (20, 28))
    assert resized.shape == (1 + 20 * 28, 64)
    assert torch.equal(resized[0], pe[0])

    # DINO ViT-S/16 dynamic_img_size + bind_dino_pos_embed passes exact LABEL_DINO probe
    model = timm.create_model("vit_small_patch16_224.dino", pretrained=False, num_classes=0, dynamic_img_size=True).eval()
    D.bind_dino_pos_embed(model)
    interp = interpolation_path(model)
    assert interp["path"] == LABEL_DINO, f"Expected {LABEL_DINO}, got {interp}"


def test_voc07_discovery_end_to_end_smoke(tmp_path: Path):
    """End-to-end smoke test of both Track 1 (native-res) and Track 2 (14x14) + --resume on synthetic VOC07."""
    voc_dir = tmp_path / "VOCdevkit" / "VOC2007"
    img_dir = voc_dir / "JPEGImages"
    ann_dir = voc_dir / "Annotations"
    split_dir = voc_dir / "ImageSets" / "Main"
    for d in (img_dir, ann_dir, split_dir):
        d.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    sizes = [(170, 130), (210, 160), (150, 195), (240, 180), (165, 165), (200, 140)]
    ids = []
    for i, (w, h) in enumerate(sizes, 1):
        img_id = f"{i:06d}"
        ids.append(img_id)
        arr = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
        Image.fromarray(arr).save(img_dir / f"{img_id}.jpg")
        (ann_dir / f"{img_id}.xml").write_text(
            f"""<annotation>
                <size><width>{w}</width><height>{h}</height><depth>3</depth></size>
                <object><name>bird</name><bndbox>
                    <xmin>{w // 4}</xmin><ymin>{h // 4}</ymin>
                    <xmax>{(3 * w) // 4}</xmax><ymax>{(3 * h) // 4}</ymax>
                </bndbox></object>
            </annotation>""",
            encoding="utf-8",
        )
    (split_dir / "trainval.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    payload = voc_runner.main([
        "--voc_root", str(tmp_path),
        "--split", "trainval",
        "--out_dir", str(out_dir),
        "--models", "dino_vits16",
        "--cal_n", "4",
        "--batch_size", "2",
        "--save_preds",
        "--smoke_random",
    ])

    assert payload["n_images"] == 6
    mres = payload["models"]["dino_vits16"]
    t1 = mres["track1_native_res"]
    t2 = mres["track2_grid14"]

    assert t1["pos_embed_interpolation"]["path"] == LABEL_DINO
    assert 0.0 <= t1["lost_native"]["corloc_05"] <= 1.0
    assert 0.0 <= t1["tokencut_native"]["corloc_05"] <= 1.0
    assert (out_dir / "preds" / "dino_vits16_lost_native_preds.pkl").is_file()
    assert (out_dir / "preds" / "dino_vits16_tokencut_native_preds.pkl").is_file()
    with open(out_dir / "preds" / "dino_vits16_lost_native_preds.pkl", "rb") as f:
        preds = pickle.load(f)
    assert len(preds) == 6

    assert t2["n_images_full"] == 6
    assert t2["n_images_cal"] == 4
    assert t2["n_images_heldout"] == 2
    for meth in voc_runner.CONT_METHODS_VOC:
        assert meth in t2["continuous_methods"]
    for meth in voc_runner.BINARY_METHODS_GRID14:
        assert meth in t2["binary_graph_methods"]
    assert (out_dir / "voc07_discovery_report.json").is_file()

    # Verify --resume reuses cached model JSON cleanly
    payload2 = voc_runner.main([
        "--voc_root", str(tmp_path),
        "--split", "trainval",
        "--out_dir", str(out_dir),
        "--models", "dino_vits16",
        "--cal_n", "4",
        "--batch_size", "2",
        "--resume",
        "--smoke_random",
    ])
    assert json.dumps(payload2["models"]["dino_vits16"]) == json.dumps(mres)
