"""Unit & mutation tests for Tier 1 + Tier 2 full-methodology protocol extensions:
  - Intervention I3 (Test-Time Registers: zero-edit invariance, neuron ranking, gate logic)
  - Intervention I4 (Closed-Form 5-Fold CV Ridge Stitching: exact math, controls, transplant depth)
  - §9.1 Top-1 Loc, GT-known Loc, and training-free k-NN@20 class prediction
  - Tier 2 VOC12 / COCO20k loaders and immutable ImageNet-1K 10k split freezer
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import timm
import torch
from PIL import Image

from adapters.timm_vit import TimmViTAdapter
from eval.metrics import gt_known_loc, knn_predict_labels, top1_loc
from interventions.forward_ops import forward_to_block_input
from interventions.i3_test_registers import (
    OutlierNeuronTracker,
    forward_with_test_time_registers,
    identify_outlier_neurons,
    select_best_n_on_calibration,
    verify_i3_gate,
)
from interventions.i4_stitching import (
    StreamingRidgeCVFitter,
    compute_transplant_depth,
    extract_matched_tokens,
    forward_stitched_tail,
)
from scripts.run_discovery_benchmarks import load_coco20k, load_voc_trainval
from scripts.run_imagenet10k_protocol import freeze_deterministic_split


def _make_tiny_vit(seed: int = 0):
    torch.manual_seed(seed)
    model = timm.create_model(
        "vit_tiny_patch16_224",
        pretrained=False,
        num_classes=10,
        img_size=64,
        depth=4,
        embed_dim=32,
        num_heads=4,
    ).eval()
    return TimmViTAdapter(), model


# --------------------------------------------------------------------------- I3 Tests
def test_i3_zero_edit_matches_native_timm():
    adapter, model = _make_tiny_vit(seed=1)
    torch.manual_seed(2)
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        native_z = model.forward_features(x)
        native_logits = model(x)
        out = forward_with_test_time_registers(
            adapter, model, x, selected_neurons=(), n_registers=0, capture_layers=(2, 3)
        )
    # model.norm(z_final) should match native forward_features to < 1e-5
    diff_feat = (model.norm(out["z_final"]) - native_z).abs().max().item()
    diff_logits = (out["logits"] - native_logits).abs().max().item()
    assert diff_feat < 1e-5, f"I3 zero-edit feature drift: {diff_feat}"
    assert diff_logits < 1e-5, f"I3 zero-edit logit drift: {diff_logits}"


def test_i3_outlier_neuron_tracker_ranks_true_trigger_first():
    rng = np.random.default_rng(42)
    tracker = OutlierNeuronTracker(layers=[0, 1], mlp_dims={0: 16, 1: 16})
    # Build 4 batches where neuron (layer=1, neuron=7) fires strongly iff is_out=True
    for _ in range(4):
        is_out = rng.random((8, 16)) < 0.1
        h0 = rng.normal(size=(8, 16, 16)).astype(np.float32)
        h1 = rng.normal(size=(8, 16, 16)).astype(np.float32)
        h1[:, :, 7] = np.where(is_out, 20.0, 0.0) + rng.normal(scale=0.1, size=(8, 16))
        tracker.update(0, torch.from_numpy(h0), is_out)
        tracker.update(1, torch.from_numpy(h1), is_out)

    ranked = tracker.rank_neurons(top_k=5)
    assert ranked[0]["layer"] == 1
    assert ranked[0]["neuron"] == 7
    assert ranked[0]["corr"] > 0.99


def test_i3_end_to_end_redirection_and_gate():
    adapter, model = _make_tiny_vit(seed=3)
    torch.manual_seed(4)
    batches = [torch.randn(2, 3, 64, 64) for _ in range(2)]
    ident = identify_outlier_neurons(adapter, model, batches, device="cpu", reference_layer=3, top_k=8)
    assert ident["n_calibration_images"] == 4

    # Redirect synthetic neurons into 2 appended test-time registers; verify shapes stay intact
    sel = [(1, 0), (2, 3)]
    out = forward_with_test_time_registers(
        adapter, model, batches[0], selected_neurons=sel, n_registers=2, capture_layers=(2, 3)
    )
    assert out["z_final"].shape == (2, 17, 32)  # 1 CLS + 16 patches (appended regs sliced cleanly)
    assert out["last_weighted_map"].shape == (2, 16)
    assert torch.allclose(out["last_weighted_map"].sum(dim=-1), torch.ones(2), atol=1e-5)

    # Verification gate tests (Guide §6)
    g_pass = verify_i3_gate(baseline_out_count=6.0, i3_out_count=2.0, baseline_task_acc=0.80, i3_task_acc=0.795)
    assert g_pass["i3_verified"] is True
    assert g_pass["h3_condition_used"] == "C2"

    g_fail_out = verify_i3_gate(baseline_out_count=6.0, i3_out_count=4.0, baseline_task_acc=0.80, i3_task_acc=0.80)
    assert g_fail_out["i3_verified"] is False
    assert g_fail_out["h3_condition_used"] == "C1"

    g_fail_task = verify_i3_gate(baseline_out_count=6.0, i3_out_count=1.0, baseline_task_acc=0.80, i3_task_acc=0.78)
    assert g_fail_task["i3_verified"] is False
    assert g_fail_task["h3_condition_used"] == "C1"

    best = select_best_n_on_calibration([
        {"n": 1, "out_reduction_frac": 0.40, "task_drop": 0.002},
        {"n": 4, "out_reduction_frac": 0.75, "task_drop": 0.004},
        {"n": 8, "out_reduction_frac": 0.75, "task_drop": 0.005},
        {"n": 32, "out_reduction_frac": 0.90, "task_drop": 0.030},  # violates 1 pt task drop!
    ])
    assert best["n"] == 4


# --------------------------------------------------------------------------- I4 Tests
def test_i4_streaming_ridge_cv_matches_exact_normal_equations():
    rng = np.random.default_rng(7)
    B, T, d_in, d_out = 25, 8, 12, 10
    X = rng.normal(size=(B, T, d_in))
    W_true = rng.normal(size=(d_in, d_out))
    b_true = rng.normal(size=(d_out,))
    Y = X @ W_true + b_true + rng.normal(scale=0.05, size=(B, T, d_out))

    # Fit in uneven mini-batches to verify streaming invariance
    fitter = StreamingRidgeCVFitter(d_in=d_in, d_out=d_out, n_folds=5, lambda_grid=(1e-3, 1e-1, 10.0))
    fitter.update(X[:7], Y[:7])
    fitter.update(X[7:19], Y[7:19])
    fitter.update(X[19:], Y[19:])
    sm = fitter.fit()

    assert sm.best_cv_r2 > 0.99
    assert sm.best_lambda == pytest.approx(1e-3)

    # Compare against direct full-matrix normal equations at best_lambda
    Xf = X.reshape(-1, d_in)
    Yf = Y.reshape(-1, d_out)
    Xc = Xf - Xf.mean(axis=0, keepdims=True)
    Yc = Yf - Yf.mean(axis=0, keepdims=True)
    W_ref = np.linalg.solve(Xc.T @ Xc + sm.best_lambda * np.eye(d_in), Xc.T @ Yc)
    b_ref = Yf.mean(axis=0) - Xf.mean(axis=0) @ W_ref
    assert np.allclose(sm.W, W_ref, atol=1e-10)
    assert np.allclose(sm.b, b_ref, atol=1e-10)


def test_i4_identity_stitch_and_shuffled_control_and_transplant_depth():
    adapter, model = _make_tiny_vit(seed=11)
    torch.manual_seed(12)
    x_tr = torch.randn(10, 3, 64, 64)
    x_val = torch.randn(4, 3, 64, 64)

    with torch.no_grad():
        z_tr, layout = forward_to_block_input(adapter, model, x_tr, target_block=2)
        t_tr = extract_matched_tokens(z_tr, layout)
        fitter = StreamingRidgeCVFitter(d_in=32, d_out=32, n_folds=5, lambda_grid=(1e-3, 1e-1))
        fitter.update(t_tr, t_tr)
        sm = fitter.fit()

        z_val, _ = forward_to_block_input(adapter, model, x_val, target_block=2)
        t_val = extract_matched_tokens(z_val, layout)
        out_ident = forward_stitched_tail(adapter, model, z_val, layout, t_val, sm, start_block_b=2, control_mode="normal")
        out_shuf = forward_stitched_tail(adapter, model, z_val, layout, t_val, sm, start_block_b=2, control_mode="shuffled", seed=0)

        from interventions.forward_ops import forward_from_block_with_interventions
        out_clean = forward_from_block_with_interventions(adapter, model, z_val, layout, start_block=2)

    assert (out_ident["last_weighted_map"] - out_clean["last_weighted_map"]).abs().max().item() < 1e-3
    assert (out_shuf["last_weighted_map"] - out_clean["last_weighted_map"]).abs().max().item() > 1e-4

    td = compute_transplant_depth(
        layer_fractions=[0.25, 0.50, 0.75, 1.00],
        stitched_aucs=[0.56, 0.64, 0.76, 0.80],
        target_clean_auc=0.80,
        threshold_ratio=0.90,  # 0.72 -> halfway between 0.50 (0.80 ratio) and 0.75 (0.95 ratio) => 0.6667
    )
    assert td["first_layer_frac_ge_threshold"] == pytest.approx(0.75)
    assert td["interpolated_layer_frac"] == pytest.approx(0.50 + (0.90 - 0.80) / (0.95 - 0.80) * 0.25, abs=1e-6)


# --------------------------------------------------------------------------- Top-1 Loc & k-NN Tests
def test_top1_loc_gt_known_and_knn_predict():
    pred_boxes = [(0, 0, 10, 10), (0, 0, 10, 10), (0, 0, 2, 2), (0, 0, 10, 10)]
    gt_boxes = [[(0, 0, 10, 10)], [(0, 0, 10, 10)], [(0, 0, 10, 10)], [(0, 0, 10, 10)]]
    pred_labels = [1, 2, 3, 4]
    gt_labels = [1, 9, 3, 4]

    gt_k, _ = gt_known_loc(pred_boxes, gt_boxes, iou_thresh=0.5)
    res = top1_loc(pred_boxes, gt_boxes, pred_labels, gt_labels, iou_thresh=0.5)
    assert gt_k == pytest.approx(0.75)
    assert res["gt_known_loc"] == pytest.approx(0.75)
    assert res["top1_cls"] == pytest.approx(0.75)
    assert res["top1_loc"] == pytest.approx(0.50)  # imgs 0 and 3 pass BOTH cls & IoU

    # Training-free k-NN classifier on clean 2-cluster embeddings
    gal = np.array([[1.0, 0.0], [0.95, 0.1], [0.0, 1.0], [0.1, 0.95]])
    gal_y = np.array([10, 10, 20, 20])
    q = np.array([[0.99, 0.05], [0.05, 0.99]])
    preds = knn_predict_labels(q, gal, gal_y, k=2)
    assert preds.tolist() == [10, 20]


# --------------------------------------------------------------------------- Tier 2 Dataset & Split Tests
def test_voc12_coco20k_loaders_and_immutable_10k_split(tmp_path: Path):
    # 1. Synthetic VOC2012 trainval
    voc = tmp_path / "VOCdevkit" / "VOC2012"
    (voc / "ImageSets" / "Main").mkdir(parents=True)
    (voc / "JPEGImages").mkdir(parents=True)
    (voc / "Annotations").mkdir(parents=True)
    Image.new("RGB", (100, 80)).save(voc / "JPEGImages" / "2012_000001.jpg")
    (voc / "ImageSets" / "Main" / "trainval.txt").write_text("2012_000001\n")
    (voc / "Annotations" / "2012_000001.xml").write_text(
        "<annotation><size><width>100</width><height>80</height></size>"
        "<object><difficult>0</difficult><bndbox><xmin>11</xmin><ymin>21</ymin><xmax>50</xmax><ymax>60</ymax></bndbox></object>"
        "<object><difficult>1</difficult><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>10</xmax><ymax>10</ymax></bndbox></object>"
        "</annotation>"
    )
    voc_items = load_voc_trainval(tmp_path, year="2012")
    assert len(voc_items) == 1
    assert voc_items[0]["gt_boxes"] == [(10.0, 20.0, 50.0, 60.0)]  # difficult=1 skipped, xmin-1 applied

    # 2. Synthetic COCO20k
    coco_dir = tmp_path / "train2014"
    coco_dir.mkdir()
    Image.new("RGB", (64, 64)).save(coco_dir / "COCO_train2014_000001.jpg")
    inst_json = tmp_path / "instances_train2014.json"
    inst_json.write_text(json.dumps({
        "images": [{"id": 1, "file_name": "COCO_train2014_000001.jpg", "width": 64, "height": 64}],
        "annotations": [
            {"image_id": 1, "iscrowd": 0, "bbox": [10, 12, 20, 30]},
            {"image_id": 1, "iscrowd": 1, "bbox": [0, 0, 64, 64]},
        ],
    }))
    coco_items = load_coco20k(coco_dir, inst_json)
    assert len(coco_items) == 1
    assert coco_items[0]["gt_boxes"] == [(10.0, 12.0, 30.0, 42.0)]  # iscrowd=1 dropped

    # 3. Immutable split freezer (excludes gallery + never overwrites)
    img_dir = tmp_path / "val"
    img_dir.mkdir()
    for i in range(10):
        Image.new("RGB", (16, 16)).save(img_dir / f"img_{i:02d}.JPEG")
    split_f = tmp_path / "frozen_split.txt"
    r1 = freeze_deterministic_split(img_dir, split_f, n_images=5, seed=0, exclude_stems={"img_00", "img_01"})
    assert r1["status"] == "created"
    stems = set(split_f.read_text().splitlines())
    assert len(stems) == 5 and "img_00" not in stems and "img_01" not in stems
    r2 = freeze_deterministic_split(img_dir, split_f, n_images=8, seed=99)
    assert r2["status"] == "existing_preserved"
    assert r2["sha256"] == r1["sha256"]


def _make_fake_in1k_dataset(tmp_path: Path, n_eval: int = 4, n_gal: int = 8):
    img_dir = tmp_path / "val"
    xml_dir = tmp_path / "val_xml"
    img_dir.mkdir()
    xml_dir.mkdir()
    eval_stems, gal_stems = [], []
    rng = np.random.default_rng(0)
    for i in range(n_eval + n_gal):
        stem = f"ILSVRC2012_val_{i + 1:08d}"
        arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
        Image.fromarray(arr).save(img_dir / f"{stem}.JPEG")
        syn = "n01440764" if (i % 2 == 0) else "n01443537"
        (xml_dir / f"{stem}.xml").write_text(
            f"<annotation><size><width>64</width><height>64</height></size>"
            f"<object><name>{syn}</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>48</xmax><ymax>48</ymax></bndbox></object>"
            f"</annotation>"
        )
        if i < n_eval:
            eval_stems.append(stem)
        else:
            gal_stems.append(stem)
    eval_split = tmp_path / "eval_split.txt"
    gal_split = tmp_path / "gal_split.txt"
    eval_split.write_text("\n".join(eval_stems) + "\n")
    gal_split.write_text("\n".join(gal_stems) + "\n")
    return img_dir, xml_dir, eval_split, gal_split


def test_e2e_i3_c2_runner_timm_and_openclip(tmp_path: Path):
    from scripts.run_i3_c2_and_top1loc import main as run_i3_main

    img_dir, xml_dir, eval_split, gal_split = _make_fake_in1k_dataset(tmp_path, n_eval=4, n_gal=8)
    out_dir = tmp_path / "out_i3"
    payload = run_i3_main([
        "--images_dir", str(img_dir),
        "--imagenet_xml_dir", str(xml_dir),
        "--eval_split_file", str(eval_split),
        "--gallery_split_file", str(gal_split),
        "--n_cal", "4",
        "--models", "dino_vits16,deit3_small_patch16_224,openclip_vitb16",
        "--batch_size", "2",
        "--out_dir", str(out_dir),
        "--smoke_random",
    ])
    assert set(payload["models"].keys()) == {"dino_vits16", "deit3_small_patch16_224", "openclip_vitb16"}
    assert "last_third_pos_0" in payload["c2_similarity"]
    assert np.isfinite(payload["models"]["dino_vits16"]["baseline"]["box_auc"])
    assert np.isfinite(payload["models"]["openclip_vitb16"]["baseline"]["knn20_top1_loc_otsu"])
    assert (out_dir / "i3_c2_top1loc_report.json").is_file()


def test_e2e_i4_stitching_runner_timm_and_openclip(tmp_path: Path):
    from scripts.run_i4_stitching import main as run_i4_main

    img_dir, xml_dir, eval_split, gal_split = _make_fake_in1k_dataset(tmp_path, n_eval=4, n_gal=10)
    out_dir = tmp_path / "out_i4"
    payload = run_i4_main([
        "--train_images_dir", str(img_dir),
        "--train_split_file", str(gal_split),
        "--n_train", "8",
        "--val_images_dir", str(img_dir),
        "--imagenet_xml_dir", str(xml_dir),
        "--val_split_file", str(eval_split),
        "--pairs", "dino_vits16:openclip_vitb16",
        "--layers", "7,10",
        "--batch_size", "2",
        "--out_dir", str(out_dir),
        "--smoke_random",
    ])
    expected = {
        "dino_vits16__to__openclip_vitb16",
        "openclip_vitb16__to__dino_vits16",
        "identity__dino_vits16",
        "identity__openclip_vitb16",
        "randinit__dino_vits16__to__openclip_vitb16",
    }
    assert set(payload["runs"].keys()) == expected
    assert np.isfinite(payload["runs"]["dino_vits16__to__openclip_vitb16"]["by_layer"]["l10"]["stitched_box_auc"])
    assert (out_dir / "i4_stitching_report.json").is_file()


def test_e2e_discovery_benchmarks_voc12_and_coco20k(tmp_path: Path):
    from scripts.run_discovery_benchmarks import main as run_disc_main

    # Synthetic VOC2012 (4 images)
    voc = tmp_path / "VOCdevkit" / "VOC2012"
    (voc / "ImageSets" / "Main").mkdir(parents=True)
    (voc / "JPEGImages").mkdir(parents=True)
    (voc / "Annotations").mkdir(parents=True)
    rng = np.random.default_rng(0)
    ids = []
    for i in range(4):
        iid = f"2012_00000{i + 1}"
        ids.append(iid)
        arr = rng.integers(0, 255, size=(80, 96, 3), dtype=np.uint8)
        Image.fromarray(arr).save(voc / "JPEGImages" / f"{iid}.jpg")
        (voc / "Annotations" / f"{iid}.xml").write_text(
            "<annotation><size><width>96</width><height>80</height></size>"
            "<object><difficult>0</difficult><bndbox><xmin>12</xmin><ymin>10</ymin><xmax>70</xmax><ymax>65</ymax></bndbox></object>"
            "</annotation>"
        )
    (voc / "ImageSets" / "Main" / "trainval.txt").write_text("\n".join(ids) + "\n")

    out_voc = tmp_path / "out_voc12"
    p_voc = run_disc_main([
        "--dataset", "voc12",
        "--voc_root", str(tmp_path),
        "--models", "dino_vits16",
        "--tracks", "both",
        "--cal_n", "2",
        "--batch_size", "2",
        "--out_dir", str(out_voc),
        "--smoke_random",
    ])
    assert p_voc["n_images"] == 4
    assert "track1_native_res" in p_voc["models"]["dino_vits16"]
    assert "track2_grid14" in p_voc["models"]["dino_vits16"]
    assert (out_voc / "voc12_discovery_report.json").is_file()

    # Synthetic COCO20k (4 images)
    coco_dir = tmp_path / "train2014"
    coco_dir.mkdir()
    imgs_meta, anns_meta = [], []
    for i in range(4):
        fn = f"COCO_train2014_{i + 1:06d}.jpg"
        arr = rng.integers(0, 255, size=(72, 88, 3), dtype=np.uint8)
        Image.fromarray(arr).save(coco_dir / fn)
        imgs_meta.append({"id": i + 1, "file_name": fn, "width": 88, "height": 72})
        anns_meta.append({"image_id": i + 1, "iscrowd": 0, "bbox": [10, 8, 40, 36]})
    inst = tmp_path / "instances_train2014.json"
    inst.write_text(json.dumps({"images": imgs_meta, "annotations": anns_meta}))

    out_coco = tmp_path / "out_coco"
    p_coco = run_disc_main([
        "--dataset", "coco20k",
        "--coco_images_dir", str(coco_dir),
        "--coco_instances_json", str(inst),
        "--models", "dino_vits16",
        "--tracks", "both",
        "--cal_n", "2",
        "--batch_size", "2",
        "--out_dir", str(out_coco),
        "--smoke_random",
    ])
    assert p_coco["n_images"] == 4
    assert "track1_native_res" in p_coco["models"]["dino_vits16"]
    assert "track2_grid14" in p_coco["models"]["dino_vits16"]
    assert (out_coco / "coco20k_discovery_report.json").is_file()
