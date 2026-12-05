"""Self-contained exact official LOST and TokenCut single-object discovery algorithms + VOC07 helpers.

Zero external repository dependencies. Implements:
- LOST (Siméoni et al., BMVC 2021, valeoai/LOST):
    * L2-normalized patch keys -> positive-correlation graph A = Xn @ Xn.T
    * Seed p* = argmin_i sum_j 1[A_ij > 0]
    * Seed expansion S = {q in top-k lowest-degree patches : A[p*, q] > 0} (k = 100)
    * Binary mask M_i = (sum_{q in S} A[i, q] > 0) -> 4-connected component containing p*
    * Tight pixel box clipped strictly to original unpadded (orig_w, orig_h)
- TokenCut (Wang et al., CVPR 2022, YangtaoWANG95/TokenCut):
    * L2-normalized patch keys -> binary thresholded affinity W_ij = 1 if cos > tau else eps (diag = 1)
    * Generalized eigenproblem (D - W) y = lambda D y solved via symmetric normalized Laplacian
      L_sym = I - D^{-1/2} W D^{-1/2} (fast subset_by_index=[0, 1] on CPU or fp64 eigh on CUDA)
    * Bipartition y > mean(y), oriented so seed = argmax(|y|) lies in foreground
    * 4-connected component containing seed -> tight pixel box clipped to original unpadded (orig_w, orig_h)
- Native-resolution zero-padded preprocessing & OpenCLIP dynamic positional-embedding interpolation.
"""
from __future__ import annotations

import math
import types
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.linalg import eigh as scipy_eigh
from scipy.ndimage import label as cc_label
from torchvision import transforms

from eval.preprocess import clip_box_to_frame, voc_box_1based_to_0based


# --------------------------------------------------------------------------- Connected-component box detection
def detect_box_from_bipartition(
    bipartition_2d: np.ndarray,
    seed_idx: int,
    patch_size: int,
    orig_hw: tuple[int, int],
) -> tuple[float, float, float, float]:
    """Extract tight [x1, y1, x2, y2] pixel box of the 4-connected component containing seed_idx.

    Matches both valeoai/LOST and YangtaoWANG95/TokenCut detect_box():
      - 4-connectivity (scipy.ndimage.label default structure)
      - Keeps strictly the component containing (seed_r, seed_c)
      - Scales patch indices by patch_size to [cmin*ps, rmin*ps, (cmax+1)*ps, (rmax+1)*ps]
      - Clips strictly to the ORIGINAL unpadded image frame (orig_w, orig_h)
    """
    mask = np.asarray(bipartition_2d, dtype=bool)
    gh, gw = mask.shape
    orig_h, orig_w = int(orig_hw[0]), int(orig_hw[1])
    ps = int(patch_size)

    labeled, n_comp = cc_label(mask)  # 4-connected by default
    seed_r = int(seed_idx) // gw
    seed_c = int(seed_idx) % gw

    cc_id = int(labeled[seed_r, seed_c]) if (0 <= seed_r < gh and 0 <= seed_c < gw) else 0
    if cc_id == 0:
        if n_comp > 0:
            counts = np.bincount(labeled.ravel())
            counts[0] = 0
            cc_id = int(np.argmax(counts))
        else:
            return clip_box_to_frame((0.0, 0.0, float(orig_w), float(orig_h)), orig_w, orig_h)

    ys, xs = np.where(labeled == cc_id)
    raw_box = (
        float(int(xs.min()) * ps),
        float(int(ys.min()) * ps),
        float((int(xs.max()) + 1) * ps),
        float((int(ys.max()) + 1) * ps),
    )
    return clip_box_to_frame(raw_box, orig_w, orig_h)


# --------------------------------------------------------------------------- Exact Official LOST (BMVC 2021)
def lost_box_from_keys(
    k_concat: np.ndarray,
    grid: tuple[int, int],
    patch_size: int,
    orig_hw: tuple[int, int],
    *,
    k_patches: int = 100,
) -> dict:
    """Exact official LOST single-object discovery box from concatenated patch keys.

    Args:
        k_concat:   (N, D) patch keys concatenated across heads (last layer for official protocol).
        grid:       (gh, gw) patch grid dimensions with gh * gw == N.
        patch_size: patch stride in pixels (16 for /16, 14 for /14).
        orig_hw:    UNPADDED (orig_h, orig_w) image height and width for final box clipping.
        k_patches:  candidate expansion size (official default = 100).
    """
    gh, gw = int(grid[0]), int(grid[1])
    # Official LOST operates in fp32
    X = np.asarray(k_concat, dtype=np.float32)
    N = X.shape[0]
    if N != gh * gw:
        raise ValueError(f"k_concat has N={N} patches, expected gh*gw={gh}*{gw}={gh * gw}")

    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / np.maximum(norms, np.float32(1e-12))
    A = Xn @ Xn.T  # (N, N) fp32 cosine similarity

    deg = (A > 0.0).sum(axis=1)
    order = np.argsort(deg, kind="mergesort")
    seed_idx = int(order[0])

    k_eff = min(int(k_patches), N)
    potentials = order[:k_eff]
    similars = potentials[A[seed_idx, potentials] > 0.0]
    if similars.size == 0:
        similars = np.array([seed_idx], dtype=np.int64)

    M = A[similars, :].sum(axis=0)  # (N,)
    bipartition = (M > 0.0).reshape(gh, gw)
    box = detect_box_from_bipartition(bipartition, seed_idx, patch_size, orig_hw)
    return {
        "box_xyxy": box,
        "seed": seed_idx,
        "bipartition": bipartition,
        "score_map": np.clip(M.astype(np.float64), 0.0, None),
    }


# --------------------------------------------------------------------------- Exact Official TokenCut (CVPR 2022)
def tokencut_box_from_keys(
    k_concat: np.ndarray,
    grid: tuple[int, int],
    patch_size: int,
    orig_hw: tuple[int, int],
    *,
    tau: float = 0.2,
    eps: float = 1e-5,
    device: torch.device | None = None,
) -> dict:
    """Exact official TokenCut Normalized Cut single-object discovery box from concatenated patch keys.

    Matches YangtaoWANG95/TokenCut object_discovery.py (ncut + detect_box for VOC07/VOC12/COCO20k):
      1. Cosine affinity W_ij = 1.0 if cos(k_i, k_j) > tau else eps; diagonal W_ii = 1.0.
      2. Fiedler vector y = D^{-1/2} v_2 of symmetric normalized Laplacian L_sym = I - D^{-1/2} W D^{-1/2}.
      3. Bipartition = (y > mean(y)); seed = argmax(|y|); if not bipartition[seed], flip y and bipartition.
      4. 4-connected component containing seed -> tight pixel box clipped to unpadded (orig_w, orig_h).

    Uses fast scipy.linalg.eigh(..., subset_by_index=[0, 1]) on CPU, or fp64 torch.linalg.eigh on CUDA
    when `device` is a CUDA device (numerically identical to < 1e-10).
    """
    gh, gw = int(grid[0]), int(grid[1])
    X = np.asarray(k_concat, dtype=np.float64)
    N = X.shape[0]
    if N != gh * gw:
        raise ValueError(f"k_concat has N={N} patches, expected gh*gw={gh}*{gw}={gh * gw}")

    if device is not None and device.type == "cuda":
        Xt = torch.as_tensor(X, dtype=torch.float64, device=device)
        Xt = Xt / torch.clamp(torch.linalg.norm(Xt, dim=1, keepdim=True), min=1e-12)
        S = Xt @ Xt.T
        W = torch.where(S > float(tau), torch.ones_like(S), torch.full_like(S, float(eps)))
        W.fill_diagonal_(1.0)
        d = W.sum(dim=1)
        d_inv_sqrt = torch.rsqrt(torch.clamp(d, min=1e-12))
        L_sym = torch.eye(N, dtype=torch.float64, device=device) - (d_inv_sqrt[:, None] * W) * d_inv_sqrt[None, :]
        L_sym = 0.5 * (L_sym + L_sym.T)
        _, evecs = torch.linalg.eigh(L_sym)
        y = (d_inv_sqrt * evecs[:, 1]).cpu().numpy()
    else:
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        Xn = X / np.maximum(norms, 1e-12)
        S = Xn @ Xn.T
        W = np.where(S > float(tau), 1.0, float(eps))
        np.fill_diagonal(W, 1.0)
        d = W.sum(axis=1)
        d_inv_sqrt = 1.0 / np.sqrt(np.maximum(d, 1e-12))
        L_sym = np.eye(N, dtype=np.float64) - (d_inv_sqrt[:, None] * W) * d_inv_sqrt[None, :]
        L_sym = 0.5 * (L_sym + L_sym.T)
        _, evecs = scipy_eigh(L_sym, subset_by_index=[0, 1])
        y = d_inv_sqrt * evecs[:, 1]

    avg = float(y.mean())
    bipartition = y > avg
    seed_idx = int(np.argmax(np.abs(y)))
    if not bool(bipartition[seed_idx]):
        y = -y
        bipartition = ~bipartition

    bipartition_2d = bipartition.reshape(gh, gw)
    # Official TokenCut border-corner check: if >=3 of 4 corners are marked foreground, flip sign
    corners = int(bipartition_2d[0, 0]) + int(bipartition_2d[0, -1]) + int(bipartition_2d[-1, 0]) + int(bipartition_2d[-1, -1])
    if corners >= 3:
        y = -y
        bipartition_2d = ~bipartition_2d
        # Re-anchor seed inside the foreground partition
        fg_flat = np.flatnonzero(bipartition_2d.ravel())
        if fg_flat.size > 0:
            seed_idx = int(fg_flat[int(np.argmax(y[fg_flat]))])
    box = detect_box_from_bipartition(bipartition_2d, seed_idx, patch_size, orig_hw)
    return {
        "box_xyxy": box,
        "seed": seed_idx,
        "bipartition": bipartition_2d,
        "eigvec": y,
    }


# --------------------------------------------------------------------------- PASCAL VOC07 dataset & XML helpers
def resolve_voc2007_dir(voc_root: str | Path) -> Path:
    """Resolve VOC2007 root containing JPEGImages/, Annotations/, and ImageSets/Main/."""
    root = Path(voc_root)
    candidates = [
        root,
        root / "VOC2007",
        root / "VOCdevkit" / "VOC2007",
    ]
    for cand in candidates:
        if (cand / "JPEGImages").is_dir() and (cand / "Annotations").is_dir():
            return cand
    raise FileNotFoundError(
        f"Could not find VOC2007 JPEGImages/ and Annotations/ under {root} "
        f"(checked {[str(c) for c in candidates]})"
    )


def parse_voc_xml(xml_path: str | Path) -> tuple[np.ndarray, int, int]:
    """Parse VOC XML into 0-based half-open [xmin-1, ymin-1, xmax, ymax] boxes, matching official LOST/TokenCut."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    orig_w = int(float(size.find("width").text))
    orig_h = int(float(size.find("height").text))
    boxes = []
    for obj in root.findall("object"):
        b = obj.find("bndbox")
        xmin = float(b.find("xmin").text)
        ymin = float(b.find("ymin").text)
        xmax = float(b.find("xmax").text)
        ymax = float(b.find("ymax").text)
        boxes.append(voc_box_1based_to_0based(xmin, ymin, xmax, ymax))
    arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return arr, orig_w, orig_h


def load_voc_split(
    voc_root: str | Path,
    *,
    split: str = "trainval",
    limit: int | None = None,
    seed: int = 0,
) -> list[dict]:
    """Load official VOC2007 split items (id, image_path, xml_path, gt_boxes, xml_w, xml_h)."""
    voc_dir = resolve_voc2007_dir(voc_root)
    img_dir = voc_dir / "JPEGImages"
    ann_dir = voc_dir / "Annotations"

    if split:
        split_file = voc_dir / "ImageSets" / "Main" / f"{split}.txt"
        if not split_file.is_file():
            raise FileNotFoundError(f"VOC split file not found: {split_file}")
        with open(split_file, "r", encoding="utf-8") as f:
            ids = [line.strip().split()[0] for line in f if line.strip()]
    else:
        ids = sorted(p.stem for p in img_dir.glob("*.jpg"))

    items: list[dict] = []
    for img_id in ids:
        img_path = img_dir / f"{img_id}.jpg"
        xml_path = ann_dir / f"{img_id}.xml"
        if not img_path.is_file() or not xml_path.is_file():
            continue
        gt_boxes, xml_w, xml_h = parse_voc_xml(xml_path)
        if len(gt_boxes) == 0:
            continue
        items.append(
            {
                "id": img_id,
                "image_path": img_path,
                "xml_path": xml_path,
                "gt_boxes": gt_boxes,
                "xml_w": xml_w,
                "xml_h": xml_h,
            }
        )

    if not items:
        raise RuntimeError(f"No valid VOC items loaded from {voc_dir} (split={split!r})")

    if limit is not None and limit < len(items):
        if seed == -1:
            items = items[: int(limit)]
        else:
            rng = np.random.default_rng(int(seed))
            idx = np.sort(rng.choice(len(items), size=int(limit), replace=False))
            items = [items[int(i)] for i in idx]
    return items


# --------------------------------------------------------------------------- Native-res zero-padding & key extraction
def load_native_padded_tensor(
    img_path: str | Path,
    patch_size: int,
    mean: Sequence[float],
    std: Sequence[float],
) -> tuple[torch.Tensor, tuple[int, int], tuple[int, int]]:
    """Load an image at native resolution, apply per-model normalization, and zero-pad to patch_size multiple.

    Returns:
        padded:  (1, 3, gh*ps, gw*ps) float32 tensor
        grid:    (gh, gw) patch grid dimensions
        orig_hw: (orig_h, orig_w) UNPADDED JPEG dimensions for box clipping
    """
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=list(mean), std=list(std)),
    ])
    with Image.open(img_path) as im:
        img = tf(im.convert("RGB"))
    c, h, w = img.shape
    ps = int(patch_size)
    gh = (h + ps - 1) // ps
    gw = (w + ps - 1) // ps
    padded = torch.zeros((c, gh * ps, gw * ps), dtype=img.dtype)
    padded[:, :h, :w] = img
    return padded.unsqueeze(0), (gh, gw), (h, w)


def interpolate_openclip_pos_embed(
    pos_embed: torch.Tensor,
    target_grid: tuple[int, int],
) -> torch.Tensor:
    """Bicubic-interpolate OpenCLIP (1 + G*G, D) positional embedding to arbitrary (gh, gw) grid."""
    gh, gw = int(target_grid[0]), int(target_grid[1])
    cls_pe = pos_embed[:1]        # (1, D)
    patch_pe = pos_embed[1:]      # (N_base, D)
    n_base, dim = patch_pe.shape
    g_base = int(round(math.sqrt(n_base)))
    if g_base * g_base != n_base:
        raise ValueError(f"Base OpenCLIP positional_embedding has non-square N={n_base}")
    if gh == g_base and gw == g_base:
        return pos_embed
    pe_2d = patch_pe.float().reshape(1, g_base, g_base, dim).permute(0, 3, 1, 2)
    pe_resized = F.interpolate(pe_2d, size=(gh, gw), mode="bicubic", align_corners=False)
    pe_flat = pe_resized.permute(0, 2, 3, 1).reshape(gh * gw, dim).to(pos_embed.dtype)
    return torch.cat([cls_pe, pe_flat], dim=0)


@torch.no_grad()
def extract_native_patch_keys(
    adapter,
    model,
    x: torch.Tensor,
    grid: tuple[int, int],
    layer_idx: int | None = None,
) -> np.ndarray:
    """Extract concatenated patch keys (gh*gw, D) at `layer_idx` (default: last block) for native-res x.

    Supports:
      - TimmViTAdapter (with dynamic_img_size=True, including register models via model.num_prefix_tokens)
      - OpenCLIPViTAdapter (with dynamic bicubic PE interpolation for arbitrary (gh, gw))
    """
    l = (adapter.n_blocks(model) - 1) if layer_idx is None else int(layer_idx)
    gh, gw = int(grid[0]), int(grid[1])
    n_expected = gh * gw

    if adapter.family == "timm_vit":
        _, k, _ = adapter.get_qkv(model, x, l)  # (1, H, T, d_h)
        n_prefix = int(getattr(model, "num_prefix_tokens", 1))
        k_patch = k[:, :, n_prefix:, :]         # (1, H, N, d_h)
        if k_patch.shape[2] != n_expected:
            raise RuntimeError(
                f"Expected {n_expected} patch tokens ({gh}x{gw}), got {k_patch.shape[2]} "
                f"(T={k.shape[2]}, num_prefix_tokens={n_prefix})"
            )
        B, H, N, d_h = k_patch.shape
        return k_patch.transpose(1, 2).reshape(N, H * d_h).float().cpu().numpy()

    if adapter.family == "open_clip_vit":
        vt = adapter._visual(model)
        z = vt.conv1(x)
        _, C, g_h_actual, g_w_actual = z.shape
        if (g_h_actual, g_w_actual) != (gh, gw):
            raise RuntimeError(f"OpenCLIP conv1 grid {(g_h_actual, g_w_actual)} != expected {(gh, gw)}")
        z = z.reshape(x.shape[0], C, -1).permute(0, 2, 1)  # (1, N, C)
        cls = vt.class_embedding.to(z.dtype).expand(z.shape[0], 1, -1)
        pe = interpolate_openclip_pos_embed(vt.positional_embedding, (gh, gw)).to(z.dtype)
        z = torch.cat([cls, z], dim=1) + pe
        z = vt.patch_dropout(z)
        z = vt.ln_pre(z)
        for blk in vt.transformer.resblocks[:l]:
            z = blk(z)
        blk = vt.transformer.resblocks[l]
        a = blk.attn
        B, T, _ = z.shape
        H, d = a.num_heads, a.head_dim
        zn = blk.ln_1(z)
        _, Wk, _ = a.in_proj_weight.chunk(3, dim=0)
        _, bk, _ = a.in_proj_bias.chunk(3, dim=0)
        k = (zn @ Wk.T + bk).reshape(B, T, H, d).transpose(1, 2)  # (1, H, 1+N, d)
        k_patch = k[:, :, 1:, :]
        return k_patch.transpose(1, 2).reshape(n_expected, H * d).float().cpu().numpy()

    raise NotImplementedError(f"Unsupported adapter family for native-res key extraction: {adapter.family!r}")


def dino_pos_embed(self, x: torch.Tensor) -> torch.Tensor:
    """Drop-in replacement for timm VisionTransformer._pos_embed matching facebookresearch/dino exactly.

    Uses bicubic interpolation with antialias=False and DINO's +0.1 scale-factor epsilon
    (github.com/facebookresearch/dino/issues/8), matching adapters/pos_embed_interp.py::LABEL_DINO.
    """
    B, H, W, C = x.shape
    x = x.view(B, H * W, C)
    N = self.pos_embed.shape[1] - 1
    if H * W == N and H == W:
        pos_embed = self.pos_embed
    else:
        class_pos_embed = self.pos_embed[:, :1]
        patch_pos_embed = self.pos_embed[:, 1:]
        dim = self.pos_embed.shape[-1]
        w0, h0 = W + 0.1, H + 0.1
        patch_pos_embed = F.interpolate(
            patch_pos_embed.reshape(1, int(math.sqrt(N)), int(math.sqrt(N)), dim).permute(0, 3, 1, 2),
            scale_factor=(h0 / math.sqrt(N), w0 / math.sqrt(N)),
            mode="bicubic",
        )
        assert int(h0) == patch_pos_embed.shape[-2] and int(w0) == patch_pos_embed.shape[-1]
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        pos_embed = torch.cat((class_pos_embed, patch_pos_embed), dim=1)
    cls_token = self.cls_token.expand(B, -1, -1)
    x = torch.cat((cls_token, x), dim=1) + pos_embed
    return self.pos_drop(x)


def bind_dino_pos_embed(model) -> None:
    """Bind exact DINO interpolate_pos_encoding onto a dynamic_img_size timm VisionTransformer."""
    model._pos_embed = types.MethodType(dino_pos_embed, model)

