# 100% Natural-Image Methodology Protocol — Resumable Colab Runbook (Tier 1 + Tier 2)

All commands below are **crash-safe (`--resume`)** and save per-model/per-pair JSON checkpoints directly to Google Drive so Colab timeouts never lose completed work.

---

## 0. Colab Setup (Run Once per Session)

```bash
# Mount Google Drive in a Python cell first:
# from google.colab import drive; drive.mount('/content/drive')

cd /content/query-blind  # or git clone your repo & git pull
pip install -q timm open_clip_torch scipy pyyaml pillow

# Point output root to Google Drive so every checkpoint survives disconnects:
export OUT_ROOT="/content/drive/MyDrive/thesis_100pct_results"
export IN1K_VAL="/content/imagenet/val"             # ILSVRC2012 val JPEGs
export IN1K_XML="/content/imagenet/val_xml"         # ILSVRC2012 val XML boxes
export IN1K_TRAIN="/content/imagenet/train"         # ILSVRC2012 train (for I4 & 10k train split)
mkdir -p "$OUT_ROOT"
```

---

## Tier 1 — Core Method Gaps (~4–5 T4 GPU hours total)

Run these **first**—they complete 100% of every intervention (`I1–I5`, `A2`), similarity condition (`C0/C1/C1_rand/C2`), and localization metric (`8/8` incl. `Top-1 Loc`).

### 1A. Extended A2 Causal Mass-Shift on AugReg & CLIP (~20 min)
Tests whether query-swap outlier-lock breaking generalizes beyond DeiT-III to Google AugReg and OpenAI/Open/MetaCLIP:

```bash
PYTHONPATH=. python3 scripts/run_deit3_i1_s4_mass_shift.py \
  --images_dir "$IN1K_VAL" \
  --imagenet_xml_dir "$IN1K_XML" \
  --models extended_a2 \
  --batch_size 32 \
  --out_dir "$OUT_ROOT/extended_a2_mass_shift" \
  --resume
```

### 1B. Intervention I3 (Test-Time Registers) + M4 Condition C2 + Training-Free Top-1 Loc (~1.5–2 hrs)
Follows Methodology Guide §5.3, §6 (Jiang et al. NeurIPS 2025), and §9.1 verbatim:
- Identifies top-64 outlier-inducing MLP neurons strictly on 500 disjoint calibration images.
- Sweeps $n \in \{1, 2, 4, 8, 16, 32\}$ on calibration to pick $n^*$.
- Enforces the mandatory verification gate (`OUT reduction >= 50%` AND `k-NN@20 drop <= 1.0 pt`) with explicit exclusion table + fallback to `C1`.
- Computes **C2** M4 rankings (`Kendall's tau-b(C0, C2)`) AND **training-free `k-NN@20 Top-1 Loc`** + **native-head `Top-1 Loc`**!

```bash
PYTHONPATH=. python3 scripts/run_i3_c2_and_top1loc.py \
  --images_dir "$IN1K_VAL" \
  --imagenet_xml_dir "$IN1K_XML" \
  --n_cal 500 \
  --batch_size 32 \
  --out_dir "$OUT_ROOT/i3_c2_top1loc" \
  --resume
```

### 1C. Intervention I4 — Closed-Form 5-Fold CV Ridge Layer Stitching (~1.5–2 hrs)
Follows Methodology Guide §6 (pp. 17–18) verbatim:
- Fits shared-across-tokens closed-form ridge map $(W, b)$ via 5-fold image-level CV over $\lambda \in \{10^{-3}\dots 10^3\}$ on unlabelled train images.
- Evaluates strictly on disjoint val images in **both directions** ($A\to B$ and $B\to A$) across depth (`l in {2, 5, 7, 8, 9, 10}`).
- Automatically runs all 3 mandatory controls: **identity** ($A\to A$), **shuffled** (lower bound), and **random-init** ViT (honest floor), and computes 90% transplant depth.

*(Note: If full ILSVRC train is not mounted yet, you can pass `--train_images_dir "$IN1K_VAL" --train_split_file configs/splits/imagenet_gallery_5000_seed1.txt --n_train 5000` for an instant strictly-disjoint 5,000-image fit, or use 10,000 ImageNet train images once mounted.)*

```bash
PYTHONPATH=. python3 scripts/run_i4_stitching.py \
  --train_images_dir "$IN1K_TRAIN" \
  --n_train 10000 \
  --val_images_dir "$IN1K_VAL" \
  --imagenet_xml_dir "$IN1K_XML" \
  --batch_size 32 \
  --out_dir "$OUT_ROOT/i4_stitching" \
  --resume
```

---

## Tier 2 — Large-Scale Natural-Image Benchmark Scaling (~15–18 T4 GPU hours total)

### 2A. PASCAL VOC2012 `trainval` (11,540 images; ~2.5 hrs)
Download VOC2012 (`VOCtrainval_11-May-2012.tar`) to `/content/voc12`, then run both Track 1 (official native binary LOST/TokenCut) and Track 2 (matched 14×14 RALR):

```bash
PYTHONPATH=. python3 scripts/run_discovery_benchmarks.py \
  --dataset voc12 \
  --voc_root /content/voc12 \
  --models zoo12 \
  --tracks both \
  --batch_size 64 \
  --out_dir "$OUT_ROOT/voc12_discovery" \
  --resume
```

### 2B. COCO20k (19,817 images from COCO2014 train; ~5 hrs)
Download `train2014.zip` + `annotations_trainval2014.zip` (and optionally official `coco_20k_filenames.txt` from `valeoai/LOST`), then run:

```bash
PYTHONPATH=. python3 scripts/run_discovery_benchmarks.py \
  --dataset coco20k \
  --coco_images_dir /content/coco/train2014 \
  --coco_instances_json /content/coco/annotations/instances_train2014.json \
  --models zoo12 \
  --tracks both \
  --batch_size 64 \
  --out_dir "$OUT_ROOT/coco20k_discovery" \
  --resume
```

### 2C. ImageNet-1K 10k Audit Val + 10k Train Scaling (~10 hrs)
First freeze immutable `seed=0` SHA-256 split files (disjoint from the 5,000-image gallery):

```bash
PYTHONPATH=. python3 scripts/run_imagenet10k_protocol.py \
  --val_images_dir "$IN1K_VAL" \
  --imagenet_xml_dir "$IN1K_XML" \
  --train_images_dir "$IN1K_TRAIN" \
  --stage freeze_splits \
  --out_root "$OUT_ROOT/imagenet10k_protocol"
```

Then run each stage one by one (replace `--stage` with `m1_m2`, `m4`, `ralr`, `i3_c2`, `i4`):

```bash
PYTHONPATH=. python3 scripts/run_imagenet10k_protocol.py \
  --val_images_dir "$IN1K_VAL" \
  --imagenet_xml_dir "$IN1K_XML" \
  --train_images_dir "$IN1K_TRAIN" \
  --stage m1_m2 \
  --models zoo12 \
  --batch_size 64 \
  --out_root "$OUT_ROOT/imagenet10k_protocol"
```

---

## Returning Results to Update the Paper & Thesis

Copy the finished JSON/MD reports from `$OUT_ROOT` into `/Users/ismaanwar/Downloads/thesis/zoo12_summaries/`:
1. `extended_a2_mass_shift/deit3_i1_s4_mass_shift.json`
2. `i3_c2_top1loc/i3_c2_top1loc_report.json`
3. `i4_stitching/i4_stitching_report.json`
4. `voc12_discovery/voc12_discovery_report.json`
5. `coco20k_discovery/coco20k_discovery_report.json`
6. `imagenet10k_protocol/` (`split_manifest.json` + stage summaries)

Once copied back, tell Antigravity and we will automatically generate the new figures, update all tables in `paper/main.tex`, and recompile the updated publication PDF!
