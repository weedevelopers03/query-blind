#!/usr/bin/env python3
"""Guide §8.1 ImageNet-1K 10k Audit Val + 10k Unlabelled Train Split Freezer & Resumable Orchestrator.

Enforces Guide §8.1 strictly:
  1. Freezes `configs/splits/imagenet_audit_10000_seed0.txt` (10,000 fixed random val images, seed=0,
     disjoint from `imagenet_gallery_5000_seed1.txt` whenever feasible) and NEVER overwrites an
     already-frozen split file.
  2. Freezes `configs/splits/imagenet_train_10000_seed0.txt` (10,000 fixed unlabelled train images,
     seed=0) for I4 linear stitching fit, RALR calibration, and CKA sampling.
  3. Logs SHA-256 digests of every frozen split file for full reproducibility.
  4. Orchestrates individual resumable stages (`m1_m2`, `m4`, `ralr`, `i3_c2`, `i4`) on the 10k splits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = REPO_ROOT / "configs" / "splits"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def freeze_deterministic_split(
    images_dir: str | Path,
    out_split_file: Path,
    *,
    n_images: int = 10000,
    seed: int = 0,
    exclude_stems: set[str] | None = None,
    store_relative_path: bool = False,
) -> dict:
    """Create a deterministic seed-frozen split file once; NEVER overwrite if it already exists."""
    out_split_file = Path(out_split_file)
    if out_split_file.exists():
        lines = [ln.strip() for ln in out_split_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return {
            "path": str(out_split_file),
            "status": "existing_preserved",
            "n_images": len(lines),
            "sha256": sha256_file(out_split_file),
        }

    root = Path(images_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Directory not found: {root}")

    exts = {".jpeg", ".jpg", ".png", ".webp"}
    excl = exclude_stems or set()
    entries = []
    # Fast os.walk scan (5-10x faster than Path.rglob on 1.28M-file ILSVRC train mounts)
    root_str = str(root)
    for dirpath, dirnames, filenames in os.walk(root_str):
        dirnames.sort()
        rel_dir = os.path.relpath(dirpath, root_str)
        for fn in sorted(filenames):
            dot = fn.rfind(".")
            if dot < 0 or fn[dot:].lower() not in exts:
                continue
            stem = fn[:dot]
            if stem in excl:
                continue
            if store_relative_path:
                entries.append(fn if rel_dir == "." else os.path.join(rel_dir, fn))
            else:
                entries.append(stem)
    entries.sort()

    if len(entries) < n_images:
        raise ValueError(f"Requested {n_images} images from {root}, but only {len(entries)} eligible images found")

    rng = np.random.default_rng(int(seed))
    idx = np.sort(rng.choice(len(entries), size=int(n_images), replace=False))
    chosen = [entries[int(i)] for i in idx]

    out_split_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_split_file.with_suffix(".txt.tmp")
    tmp.write_text("\n".join(chosen) + "\n", encoding="utf-8")
    tmp.replace(out_split_file)

    return {
        "path": str(out_split_file),
        "status": "created",
        "n_images": len(chosen),
        "sha256": sha256_file(out_split_file),
    }


def _run_cmd(cmd: list[str], dry_run: bool = False) -> None:
    print("[CMD]", " ".join(cmd), flush=True)
    if not dry_run:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT)
        subprocess.run(cmd, check=True, cwd=str(REPO_ROOT), env=env)


def main(argv=None):
    ap = argparse.ArgumentParser(description="ImageNet-1K 10k Protocol Split Freezer & Stage Orchestrator.")
    ap.add_argument("--val_images_dir", required=True, help="ILSVRC2012 val images directory")
    ap.add_argument("--imagenet_xml_dir", required=True, help="ILSVRC2012 val XML boxes directory")
    ap.add_argument("--train_images_dir", default=None, help="ILSVRC2012 train images directory (required for train10k / i4)")
    ap.add_argument("--stage", default="freeze_splits", choices=("freeze_splits", "m1_m2", "m4", "ralr", "i3_c2", "i4", "all"))
    ap.add_argument("--models", default="zoo12")
    ap.add_argument("--out_root", default="results/imagenet10k_protocol")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--n_val", type=int, default=10000)
    ap.add_argument("--n_train", type=int, default=10000)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args(argv)

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    gal_file = SPLITS_DIR / "imagenet_gallery_5000_seed1.txt"
    excl_gal = set()
    if gal_file.exists():
        excl_gal = {ln.strip() for ln in gal_file.read_text(encoding="utf-8").splitlines() if ln.strip()}

    val_split = SPLITS_DIR / f"imagenet_audit_{args.n_val}_seed0.txt"
    manifest = {
        "val_10k": freeze_deterministic_split(
            args.val_images_dir, val_split, n_images=args.n_val, seed=0, exclude_stems=excl_gal, store_relative_path=False
        )
    }

    train_split = SPLITS_DIR / f"imagenet_train_{args.n_train}_seed0.txt"
    if args.train_images_dir:
        manifest["train_10k"] = freeze_deterministic_split(
            args.train_images_dir, train_split, n_images=args.n_train, seed=0, store_relative_path=True
        )

    (out_root / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)

    if args.stage == "freeze_splits":
        return manifest

    py = sys.executable
    stages = ("m1_m2", "m4", "ralr", "i3_c2", "i4") if args.stage == "all" else (args.stage,)

    for st in stages:
        if st == "m1_m2":
            _run_cmd([
                py, "scripts/run_pilot_m1_m2.py",
                "--dataset", "imagenet",
                "--images_dir", args.val_images_dir,
                "--imagenet_xml_dir", args.imagenet_xml_dir,
                "--split_file", str(val_split),
                "--n_images", str(args.n_val),
                "--models", args.models,
                "--batch_size", str(args.batch_size),
                "--out_dir", str(out_root / "m1_m2_10k"),
                "--resume",
            ], dry_run=args.dry_run)
        elif st == "m4":
            _run_cmd([
                py, "scripts/run_pilot_similarity_m4.py",
                "--dataset", "imagenet",
                "--images_dir", args.val_images_dir,
                "--imagenet_xml_dir", args.imagenet_xml_dir,
                "--split_file", str(val_split),
                "--models", args.models,
                "--batch_size", str(args.batch_size),
                "--out_dir", str(out_root / "m4_10k"),
                "--resume",
            ], dry_run=args.dry_run)
        elif st == "ralr":
            _run_cmd([
                py, "scripts/run_pilot_ralr.py",
                "--dataset", "imagenet",
                "--images_dir", args.val_images_dir,
                "--imagenet_xml_dir", args.imagenet_xml_dir,
                "--split_file", str(val_split),
                "--models", args.models,
                "--batch_size", str(args.batch_size),
                "--out_dir", str(out_root / "ralr_10k"),
                "--resume",
            ], dry_run=args.dry_run)
        elif st == "i3_c2":
            _run_cmd([
                py, "scripts/run_i3_c2_and_top1loc.py",
                "--images_dir", args.val_images_dir,
                "--imagenet_xml_dir", args.imagenet_xml_dir,
                "--eval_split_file", str(val_split),
                "--gallery_split_file", str(gal_file),
                "--models", args.models,
                "--batch_size", str(args.batch_size),
                "--out_dir", str(out_root / "i3_c2_top1loc_10k"),
                "--resume",
            ], dry_run=args.dry_run)
        elif st == "i4":
            if not args.train_images_dir:
                raise ValueError("--train_images_dir is required for stage 'i4'")
            _run_cmd([
                py, "scripts/run_i4_stitching.py",
                "--train_images_dir", args.train_images_dir,
                "--train_split_file", str(train_split),
                "--n_train", str(args.n_train),
                "--val_images_dir", args.val_images_dir,
                "--imagenet_xml_dir", args.imagenet_xml_dir,
                "--val_split_file", str(val_split),
                "--batch_size", str(args.batch_size),
                "--out_dir", str(out_root / "i4_stitching_10k"),
                "--resume",
            ], dry_run=args.dry_run)
    return manifest


if __name__ == "__main__":
    main()
