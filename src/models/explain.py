"""Gradient-weighted Attention Rollout / Spatial Forgery Heatmap for GenD-CLIP ViT."""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch

from .gend_clip import GenDCLIP, preprocess_224_batch


def compute_forgery_heatmap(
    model: GenDCLIP,
    crop_224_rgb: np.ndarray,
    device: str = "cpu",
    target_class: int = 1,
) -> np.ndarray:
    """Compute (224, 224) float32 spatial attention/grad heatmap in [0, 1] for forgery logit.

    Uses gradient-weighted attention rollout across the last 4 ViT blocks wrt
    (logit_fake - logit_real), highlighting facial blending/mouth/eye anomaly regions.
    """
    was_training = model.training
    model.eval()

    x = preprocess_224_batch(crop_224_rgb).to(device)
    x.requires_grad_(True)

    # Enable attention output safely (disable flash/sdpa fastpath if needed by transformers)
    prev_attn_impl = getattr(model.vision.config, "_attn_implementation", None)
    try:
        if hasattr(model.vision.config, "_attn_implementation"):
            model.vision.config._attn_implementation = "eager"
        out = model(x, output_attentions=True)
    except Exception:
        out = model(x, output_attentions=False)
    finally:
        if prev_attn_impl is not None:
            model.vision.config._attn_implementation = prev_attn_impl

    logits = out["logits_bin"][0]
    score = logits[target_class] - logits[1 - target_class]

    attns = out.get("attentions")
    model.zero_grad(set_to_none=True)

    if attns:
        for a in attns:
            if a.requires_grad:
                a.retain_grad()
        score.backward()

        # Gradient-weighted attention rollout on last 4 transformer blocks
        num_tokens = attns[-1].shape[-1]
        grid_side = int(round(math.sqrt(max(num_tokens - 1, 1))))
        rollout = np.eye(num_tokens, dtype=np.float32)

        for attn in attns[-4:]:
            a_np = attn[0].detach().cpu().numpy()  # (H, N, N)
            if attn.grad is not None:
                g_np = np.maximum(attn.grad[0].detach().cpu().numpy(), 0.0)
                weighted = np.maximum(a_np * g_np, 0.0).mean(axis=0)
            else:
                weighted = a_np.mean(axis=0)
            if weighted.sum() <= 1e-12:
                weighted = a_np.mean(axis=0)
            weighted = weighted + 0.5 * np.eye(num_tokens, dtype=np.float32)
            weighted = weighted / np.maximum(weighted.sum(axis=-1, keepdims=True), 1e-8)
            rollout = weighted @ rollout

        cls_to_patches = rollout[0, 1:]
        if cls_to_patches.size == grid_side * grid_side:
            grid = cls_to_patches.reshape(grid_side, grid_side)
        else:
            # Fallback to input gradient saliency
            grad = x.grad[0].detach().abs().mean(dim=0).cpu().numpy()
            grid = cv2.resize(grad, (14, 14), interpolation=cv2.INTER_AREA)
    else:
        score.backward()
        grad = x.grad[0].detach().abs().mean(dim=0).cpu().numpy()
        grid = cv2.GaussianBlur(grad, (15, 15), sigmaX=4.0)

    grid = grid.astype(np.float32)
    grid = grid - float(grid.min())
    denom = float(grid.max())
    if denom > 1e-8:
        grid = grid / denom

    heatmap = cv2.resize(grid, (224, 224), interpolation=cv2.INTER_CUBIC)
    heatmap = np.clip(heatmap, 0.0, 1.0).astype(np.float32)
    # Soft suppress outer 8% margin so attention centers cleanly on face/blending boundary
    yy, xx = np.mgrid[0:224, 0:224]
    radial = np.sqrt(((xx - 112.0) / 112.0) ** 2 + ((yy - 112.0) / 112.0) ** 2)
    border_taper = np.clip(1.25 - 0.35 * radial, 0.35, 1.0).astype(np.float32)
    heatmap = heatmap * border_taper
    if heatmap.max() > 1e-8:
        heatmap = heatmap / float(heatmap.max())

    if was_training:
        model.train()
    return heatmap


def overlay_heatmap_on_face(
    crop_224_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a [0, 1] spatial heatmap onto a 224x224 RGB face crop and return RGB uint8."""
    hm_u8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
    cm_bgr = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    cm_rgb = cv2.cvtColor(cm_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    base = np.asarray(crop_224_rgb, dtype=np.float32)
    weight = (alpha * np.clip(heatmap, 0.0, 1.0))[..., None]
    blended = (1.0 - weight) * base + weight * cm_rgb
    return np.clip(blended, 0, 255).astype(np.uint8)
