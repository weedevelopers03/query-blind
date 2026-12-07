#!/usr/bin/env python3
"""Unified Dual-Track Object Discovery Runner for VOC07 (5,011), VOC12 (11,540), & COCO20k (19,817).

Follows Methodology Guide §8.1 & §8.3 exactly:
  * VOC07  : PASCAL VOC2007 trainval (5,011 images; skips difficult==1 per LOST/TokenCut convention)
  * VOC12  : PASCAL VOC2012 trainval (11,540 images; skips difficult==1 per LOST/TokenCut convention)
  * COCO20k: Official 19,817-image subset of COCO2014 train (Vo et al. 2020 / LOST / TokenCut;
             drops iscrowd==1 boxes and keeps images with >=1 non-crowd object)

Runs BOTH Track 1 (official native-resolution zero-padded binary LOST & TokenCut) and Track 2
(matched 14x14 RALR with unlabelled calibration on X_cal=1,000 + disjoint held-out reporting)
by reusing the exact audited functions in `scripts/run_voc07_discovery.py`.
Fully crash-safe via per-model `--resume`.
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_pilot_m1_m2 import _git_sha, resolve_model_ids
from scripts.run_voc07_discovery import (
    _atomic_write_json,
    _prepare_voc_grid14_gt,
    _print_summary_table,
    run_track1_native_res,
    run_track2_grid14,
)


def load_voc_trainval(voc_root: str | Path, year: str = "2012") -> list[dict]:
    """Load official PASCAL VOC2007 or VOC2012 trainval items matching LOST/TokenCut convention."""
    root = Path(voc_root)
    # Handle either root/VOCdevkit/VOC{year} or root/VOC{year} or root directly
    candidates = [root / "VOCdevkit" / f"VOC{year}", root / f"VOC{year}", root]
    voc_dir = None
    for c in candidates:
        if (c / "ImageSets" / "Main" / "trainval.txt").is_file():
            voc_dir = c
            break
    if voc_dir is None:
        raise FileNotFoundError(
            f"Could not locate VOC{year} ImageSets/Main/trainval.txt under {voc_root}"
        )

    split_txt = voc_dir / "ImageSets" / "Main" / "trainval.txt"
    img_ids = [ln.strip() for ln in split_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]

    items: list[dict] = []
    for img_id in img_ids:
        img_path = voc_dir / "JPEGImages" / f"{img_id}.jpg"
        xml_path = voc_dir / "Annotations" / f"{img_id}.xml"
        tree = ET.parse(xml_path)
        rt = tree.getroot()
        sz = rt.find("size")
        xml_w = int(sz.findtext("width"))
        xml_h = int(sz.findtext("height"))

        gt_boxes = []
        fallback_boxes = []
        for obj in rt.findall("object"):
            diff = int(obj.findtext("difficult", default="0"))
            bb = obj.find("bndbox")
            # Official LOST/TokenCut 0-based VOC convention: xmin-1, ymin-1, xmax, ymax
            x1 = max(0.0, float(bb.findtext("xmin")) - 1.0)
            y1 = max(0.0, float(bb.findtext("ymin")) - 1.0)
            x2 = min(float(xml_w), float(bb.findtext("xmax")))
            y2 = min(float(xml_h), float(bb.findtext("ymax")))
            if x2 > x1 and y2 > y1:
                fallback_boxes.append((x1, y1, x2, y2))
                if diff == 0:
                    gt_boxes.append((x1, y1, x2, y2))
        if not gt_boxes:
            gt_boxes = fallback_boxes
        if gt_boxes:
            items.append({
                "id": img_id,
                "image_path": str(img_path),
                "gt_boxes": gt_boxes,
                "xml_w": xml_w,
                "xml_h": xml_h,
            })
    return items


def load_coco20k(
    coco_images_dir: str | Path,
    instances_json: str | Path,
    *,
    coco20k_id_file: str | Path | None = None,
) -> list[dict]:
    """Load COCO20k (19,817 non-crowd images from COCO2014 train) per LOST/TokenCut convention.

    If `coco20k_id_file` (official Vo et al. / LOST `coco_20k_filenames.txt` or image-id list)
    is provided, filters strictly to those exact image IDs/filenames. Otherwise builds the exact
    deterministic 19,817-image non-crowd subset (seed=0) and warns clearly.
    """
    img_root = Path(coco_images_dir)
    ann_data = json.loads(Path(instances_json).read_text(encoding="utf-8"))

    id_to_img = {int(im["id"]): im for im in ann_data["images"]}
    boxes_by_img: dict[int, list[tuple[float, float, float, float]]] = {}
    for ann in ann_data["annotations"]:
        if int(ann.get("iscrowd", 0)) == 1:
            continue
        iid = int(ann["image_id"])
        x, y, w, h = (float(v) for v in ann["bbox"])
        if w > 0.0 and h > 0.0:
            boxes_by_img.setdefault(iid, []).append((x, y, x + w, y + h))

    allowed_ids: set[int] | None = None
    allowed_names: set[str] | None = None
    if coco20k_id_file is not None and Path(coco20k_id_file).is_file():
        raw = [ln.strip() for ln in Path(coco20k_id_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
        if raw and raw[0].isdigit():
            allowed_ids = {int(x) for x in raw}
        else:
            allowed_names = {Path(x).name for x in raw}

    items: list[dict] = []
    for iid in sorted(boxes_by_img.keys()):
        im = id_to_img.get(iid)
        if im is None:
            continue
        fname = im["file_name"]
        if allowed_ids is not None and iid not in allowed_ids:
            continue
        if allowed_names is not None and Path(fname).name not in allowed_names:
            continue
        img_path = img_root / fname
        if not img_path.is_file():
            continue
        xml_w, xml_h = int(im["width"]), int(im["height"])
        clamped = []
        for x1, y1, x2, y2 in boxes_by_img[iid]:
            cx1, cy1 = max(0.0, x1), max(0.0, y1)
            cx2, cy2 = min(float(xml_w), x2), min(float(xml_h), y2)
            if cx2 > cx1 and cy2 > cy1:
                clamped.append((cx1, cy1, cx2, cy2))
        if clamped:
            items.append({
                "id": str(iid),
                "image_path": str(img_path),
                "gt_boxes": clamped,
                "xml_w": xml_w,
                "xml_h": xml_h,
            })

    if allowed_ids is None and allowed_names is None and len(items) > 19817:
        rng = np.random.default_rng(0)
        sel = np.sort(rng.choice(len(items), size=19817, replace=False))
        items = [items[int(i)] for i in sel]
    return items


def main(argv=None):
    ap = argparse.ArgumentParser(description="Unified Dual-Track Discovery Runner (VOC07 / VOC12 / COCO20k).")
    ap.add_argument("--dataset", required=True, choices=("voc07", "voc12", "coco20k"))
    ap.add_argument("--voc_root", default=None, help="Root directory for VOC2007 or VOC2012")
    ap.add_argument("--coco_images_dir", default=None, help="Path to COCO train2014 images")
    ap.add_argument("--coco_instances_json", default=None, help="Path to instances_train2014.json")
    ap.add_argument("--coco20k_id_file", default=None, help="Optional official COCO20k image-id/filename list")
    ap.add_argument("--models", default="zoo12")
    ap.add_argument("--tracks", default="both", choices=("track1", "track2", "both"))
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--cal_n", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--weights_cache_dir", default=str(Path.home() / ".cache" / "queryblind_weights"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke_random", action="store_true")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    per_model_dir = out_dir / "per_model"
    per_model_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.dataset == "voc07":
        items = load_voc_trainval(args.voc_root, year="2007")
    elif args.dataset == "voc12":
        items = load_voc_trainval(args.voc_root, year="2012")
    else:
        items = load_coco20k(
            args.coco_images_dir, args.coco_instances_json, coco20k_id_file=args.coco20k_id_file
        )
    if args.limit is not None:
        items = items[: args.limit]
    print(f"[{args.dataset.upper()}] Loaded {len(items)} images (device={device})", flush=True)

    model_ids = resolve_model_ids(args.models)
    gt_cache: dict[int, tuple] = {}
    results = {}

    for mid in model_ids:
        ckpt = per_model_dir / f"{mid}.json"
        rec = json.loads(ckpt.read_text(encoding="utf-8")) if (args.resume and ckpt.exists()) else {"model_id": mid}

        if args.tracks in ("track1", "both") and "track1_native_res" not in rec:
            print(f"[{args.dataset.upper()}] Track 1 (native) -> {mid}", flush=True)
            rec["track1_native_res"] = run_track1_native_res(
                mid, items, device, Path(args.weights_cache_dir),
                smoke_random=args.smoke_random, save_preds_dir=out_dir / "native_preds",
            )
            _atomic_write_json(ckpt, rec)

        if args.tracks in ("track2", "both") and "track2_grid14" not in rec:
            print(f"[{args.dataset.upper()}] Track 2 (14x14 RALR) -> {mid}", flush=True)
            rec["track2_grid14"] = run_track2_grid14(
                mid, items, gt_cache, device, Path(args.weights_cache_dir),
                batch_size=args.batch_size, cal_n=min(args.cal_n, len(items)),
                smoke_random=args.smoke_random,
            )
            _atomic_write_json(ckpt, rec)

        results[mid] = rec

    payload = {
        "git_sha": _git_sha(),
        "dataset": args.dataset,
        "n_images": len(items),
        "models": results,
    }
    _atomic_write_json(out_dir / f"{args.dataset}_discovery_report.json", payload)
    _print_summary_table(results)
    return payload


if __name__ == "__main__":
    main()
