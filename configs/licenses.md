# Checkpoint & Dataset Licenses (Methodology Guide §8.5)

Auto-generated from `configs/checkpoints.yaml` for all 24 evaluated Vision Transformer checkpoints (`ZOO24_SPECS`) and benchmark datasets.

## Evaluated Checkpoints (`Zoo-24`)

| # | Model ID | Set | Objective | Architecture | Params (M) | Pretrain Data | License | Source |
|---:|---|---|---|---|---:|---|---|---|
| 1 | `dino_vits16` | A | `self_distillation` | ViT-S/16 | 21.7 | IN1k | **Apache-2.0** | `timm/vit_small_patch16_224.dino` |
| 2 | `deit3_small_patch16_224` | A | `label_supervised` | ViT-S/16 | 22.1 | IN1k | **Apache-2.0** | `timm/deit3_small_patch16_224` |
| 3 | `ibot_vits16` | A | `self_distillation` | ViT-S/16 | 21 | IN1k | **Apache-2.0** | `github.com/bytedance/ibot` |
| 4 | `mocov3_vitb16` | A | `contrastive` | ViT-B/16 | 86 | IN1k | **CC-BY-NC-4.0** | `github.com/facebookresearch/moco-v3` |
| 5 | `mae_vitb16` | A | `reconstruction` | ViT-B/16 | 86 | IN1k | **CC-BY-NC-4.0** | `github.com/facebookresearch/mae` |
| 6 | `dinov2_vitb14` | B | `self_distillation` | ViT-B/14 | 86.6 | LVD-142M | **Apache-2.0** | `timm/vit_base_patch14_dinov2.lvd142m` |
| 7 | `dinov2_vitb14_reg` | B | `self_distillation` | ViT-B/14 | 86.6 | LVD-142M | **Apache-2.0** | `timm/vit_base_patch14_reg4_dinov2.lvd142m` |
| 8 | `openclip_vitb16` | F | `image_text_contrastive` | ViT-B/16 | 86.2 | LAION-2B-en | **MIT** | `open_clip: ViT-B-16 / laion2b_s34b_b88k` |
| 9 | `dinov2_vits14` | B | `self_distillation` | ViT-S/14 | 22.1 | LVD-142M | **Apache-2.0** | `timm/vit_small_patch14_dinov2.lvd142m` |
| 10 | `dinov2_vits14_reg` | B | `self_distillation` | ViT-S/14 | 22.1 | LVD-142M | **Apache-2.0** | `timm/vit_small_patch14_reg4_dinov2.lvd142m` |
| 11 | `deit3_small_patch16_224_in21k` | E | `label_supervised` | ViT-S/16 | 22.1 | IN21k (fine-tuned on IN1k) | **Apache-2.0** | `timm/deit3_small_patch16_224.fb_in22k_ft_in1k` |
| 12 | `metaclip_vitb16` | C | `image_text_contrastive` | ViT-B/16 | 86.0 | MetaCLIP-2.5B (2.5B image-text pairs) | **CC-BY-NC-4.0** | `timm/vit_base_patch16_clip_224.metaclip_2pt5b` |
| 13 | `dino_vitb16` | A | `self_distillation` | ViT-B/16 | 85.8 | IN1k | **Apache-2.0** | `timm/vit_base_patch16_224.dino` |
| 14 | `mocov3_vits16` | A | `contrastive` | ViT-S/16 (12 heads) | 21.7 | IN1k | **CC-BY-NC-4.0** | `github.com/facebookresearch/moco-v3` |
| 15 | `dinov2_vitl14` | B | `self_distillation` | ViT-L/14 | 304.4 | LVD-142M | **Apache-2.0** | `timm/vit_large_patch14_dinov2.lvd142m` |
| 16 | `dinov2_vitl14_reg` | B | `self_distillation` | ViT-L/14 | 304.4 | LVD-142M | **Apache-2.0** | `timm/vit_large_patch14_reg4_dinov2.lvd142m` |
| 17 | `augreg_vits16_in21k` | E | `label_supervised` | ViT-S/16 | 22.1 | IN21k | **Apache-2.0** | `timm/vit_small_patch16_224.augreg_in21k` |
| 18 | `augreg_vitb16_in21k` | E | `label_supervised` | ViT-B/16 | 86.6 | IN21k | **Apache-2.0** | `timm/vit_base_patch16_224.augreg_in21k` |
| 19 | `augreg_vitl16_in21k` | E | `label_supervised` | ViT-L/16 | 304.3 | IN21k | **Apache-2.0** | `timm/vit_large_patch16_224.augreg_in21k` |
| 20 | `deit3_base_patch16_224` | A | `label_supervised` | ViT-B/16 | 86.6 | IN1k | **Apache-2.0** | `timm/deit3_base_patch16_224.fb_in1k` |
| 21 | `deit3_base_patch16_224_in21k` | E | `label_supervised` | ViT-B/16 | 86.6 | IN21k (fine-tuned on IN1k) | **Apache-2.0** | `timm/deit3_base_patch16_224.fb_in22k_ft_in1k` |
| 22 | `openai_clip_vitb16` | F | `image_text_contrastive` | ViT-B/16 | 86.2 | WIT-400M | **MIT** | `timm/vit_base_patch16_clip_224.openai` |
| 23 | `openclip_vitl14` | F | `image_text_contrastive` | ViT-L/14 | 304.0 | LAION-2B-en | **MIT** | `timm/vit_large_patch14_clip_224.laion2b` |
| 24 | `metaclip_vitl14` | C | `image_text_contrastive` | ViT-L/14 | 304.0 | MetaCLIP-2.5B | **CC-BY-NC-4.0** | `timm/vit_large_patch14_clip_224.metaclip_2pt5b` |

## Benchmark Datasets

| Dataset | Split Evaluated | License / Access Terms |
|---|---|---|
| **CUB-200-2011** | `test` (`5,794` full / `500` matched pilot, seed 0) | Research use (Caltech Vision Lab, Wah et al. 2011) |
| **ImageNet-1K (ILSVRC2012)** | `val` (`1,000` pilot split, seed 0) | Custom non-commercial research license (ImageNet Terms of Access) |
| **OpenImages30k** (Choe et al., CVPR 2020) | `test` (`4,999` pixel masks) | CC-BY 4.0 annotations / CC-BY 2.0 images (Google Open Images) |
| **PASCAL VOC2007** | `trainval` (`5,011` images, discovery convention) | Flickr Terms of Use / PASCAL VOC academic research terms |
| **Waterbirds** (Sagawa et al., ICLR 2020) | `test` (`2,000` / `5,794` CUB + Places composite) | Research use (derived from CUB-200-2011 + Places365) |

## Notes

- **CC-BY-NC-4.0 checkpoints** (`mocov3_vits16`, `mocov3_vitb16`, `mae_vitb16`, `metaclip_vitb16`, `metaclip_vitl14`) are non-commercial research weights; no model weights are redistributed in this repository (code and evaluation summaries only).
- All other evaluated checkpoints carry permissive **Apache-2.0** or **MIT** licenses.
- Optional future extensions (`DINOv3` custom Meta license, `RAD-DINO` MSRLA, `MedSigLIP` HAI-DEF terms) are excluded from `Zoo-24` and documented in `configs/checkpoints.yaml`.
