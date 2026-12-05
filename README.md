# Query-Blind Localization: A Training-Free Causal Audit of Vision Foundation Models

Reproducible codebase for the MS Thesis and conference paper audit of how pretraining supervision routes object vs. shortcut information in frozen Vision Transformers (**Zoo-12** full audit + **VOC07** exact LOST/TokenCut discovery + **Zoo-24** scaling audit).

- **OSF Pre-Registration:** <https://osf.io/qtj86> (pre-registration split-freeze commit recorded in `GIT_SHA`: `e3a9cf0f889173208c88b747951be5ad71a6cfd6`)
- **Automated Correctness & Regression Suite:** `make test` (runs all 18 test modules in `tests/`, including Guide §1.3 reconstruction tests)
- **Publication Figures (Figures 1–9):** `make figures` (regenerates all 9 figures verbatim from archived JSON/CSV reports)

## Repository Layout

| Path | Purpose |
|---|---|
| `adapters/` | Unified frozen ViT adapters (`timm_vit.py`, `open_clip_vit.py`, `map_head.py`, `dinov3_hf.py`) & DINO bicubic PE interpolation (`pos_embed_interp.py`) |
| `measures/` | Observational measures: **M1** QII (`qii.py`), **M2** unbiased `ω²_key` (`keydom.py`), **M3** Kobayashi routing & Lappe–Giese `RR` (`routing.py`), **M4** debiased CKA / Procrustes / cosine mKNN (`similarity.py`) |
| `interventions/` | Forward-pass causal edits: zero-edit-verified hooks (`forward_ops.py`), **I1** query replacement & **I2** equal-count token knockout (`i1_i2.py`), exploratory **I5** (`i5_cls_rand.py`) |
| `ralr/` | Training-free Routing-Aware Localization Readout (`readout.py`) & exact official LOST / TokenCut object discovery (`discovery.py`) |
| `eval/` | Canonical coordinate/box transforms (`preprocess.py`) & localization metrics with explicit `tunes_on_boxes` tags (`metrics.py`) |
| `stats/` | Pre-registered 5-test Holm–Bonferroni family, crossed REML LMM, H2b IUT conjunction, H3 multi-cell Bonferroni, H5 sign test, and §10.3 confound regression (`confirmatory.py`) |
| `scripts/` | Reproducible experiment runners for Pilot-8, Zoo-12, full CUB-5,794, OpenImages30k, DeiT-III A2 mass shift, VOC07 (`N=5,011`), and Zoo-24 (`24` ViTs) |
| `figures/` | Publication figure scripts `fig1`–`fig9` (300-DPI PNG + vector PDF) |
| `configs/` | Verified checkpoint registry (`checkpoints.yaml`), license inventory (`licenses.md`), and SHA-256 frozen dataset splits (`splits/`) |
| `docs/` | OSF pre-registration protocol (`osf_preregistration.md`) |
| `tests/` | Full unit, mutation, and end-to-end smoke test suite (`make test`) |

## Quickstart

```bash
# Run the full test suite (all 18 test files, ~135 tests)
make test

# Regenerate all 9 publication figures from archived results
make figures RESULTS_DIR=../zoo12_summaries FIG_OUT=../thesis_draft/figures
```
