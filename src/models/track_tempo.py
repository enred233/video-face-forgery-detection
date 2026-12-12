"""TrackTempoNet: Image-quality-weighted temporal forgery localization & portrait identity fusion network."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

TemporalBackboneType = Literal["bigru", "tcn", "transformer"]


class DilatedTCNBlock(nn.Module):
    """Residual dilated 1D convolution block for temporal sequence ablation."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.norm1 = nn.GroupNorm(4, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.norm2 = nn.GroupNorm(4, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        h = x.transpose(1, 2)
        y = F.gelu(self.norm1(self.conv1(h)))
        y = self.drop(y)
        y = self.norm2(self.conv2(y))
        return F.gelu((h + y).transpose(1, 2))


class TrackTempoNet(nn.Module):
    """BiGRU temporal forgery localization & identity fusion model weighted by 6 face quality indicators.

    Per-frame inputs:
        z_cls:       (B, T, D_z)   L2-normalized CLIP [CLS] feature (768-d for ViT-B/16, 1024-d for ViT-L/14)
        logits_bin:  (B, T, 2)     Static binary forgery logits
        logits_type: (B, T, 3)     Static 3-class semantic logits
        q_t:         (B, T, 6)     6 face quality indicators (area, det_score, sharpness, yaw, residual, velocity)
        id_feats:    (B, T, 4)     [s_id_mean, s_id_max, has_ref, id_jitter]
    """

    def __init__(
        self,
        z_dim: int = 768,
        proj_dim: int = 64,
        hidden_dim: int = 64,
        backbone: TemporalBackboneType = "bigru",
        use_quality_gate: bool = True,
        use_frame_diff: bool = True,
        ref_dropout_prob: float = 0.50,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.z_dim = int(z_dim)
        self.proj_dim = int(proj_dim)
        self.hidden_dim = int(hidden_dim)
        self.backbone_type: TemporalBackboneType = backbone
        self.use_quality_gate = bool(use_quality_gate)
        self.use_frame_diff = bool(use_frame_diff)
        self.ref_dropout_prob = float(ref_dropout_prob)

        # Project static CLIP CLS token to compact 64-d representation z_tilde
        self.z_proj = nn.Sequential(
            nn.Linear(z_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )

        # Quality gate MLP: q_t (6) -> scalar gate g_t in (0, 1)
        self.quality_gate_mlp = nn.Sequential(
            nn.Linear(6, 24),
            nn.GELU(),
            nn.Linear(24, 1),
        )

        # Forgery stream: z_tilde (64) + logits_bin (2) + logits_type (3) + frame_diff (1) = 70
        self.forgery_in_dim = proj_dim + 2 + 3 + 1
        # Identity + quality stream: id_feats (4) + q_t (6) = 10
        self.aux_in_dim = 4 + 6
        self.step_dim = self.forgery_in_dim + self.aux_in_dim  # 80

        self.in_norm = nn.LayerNorm(self.step_dim)
        self.in_proj = nn.Linear(self.step_dim, hidden_dim * 2)

        seq_dim = hidden_dim * 2  # 128
        if backbone == "bigru":
            self.seq_net = nn.GRU(
                input_size=seq_dim,
                hidden_size=hidden_dim,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=dropout,
            )
        elif backbone == "tcn":
            self.seq_net = nn.Sequential(
                DilatedTCNBlock(seq_dim, kernel_size=3, dilation=1, dropout=dropout),
                DilatedTCNBlock(seq_dim, kernel_size=3, dilation=2, dropout=dropout),
                DilatedTCNBlock(seq_dim, kernel_size=3, dilation=4, dropout=dropout),
            )
        elif backbone == "transformer":
            enc_layer = nn.TransformerEncoderLayer(
                d_model=seq_dim,
                nhead=4,
                dim_feedforward=seq_dim * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.seq_net = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        else:
            raise ValueError(f"Unsupported TrackTempoNet backbone: {backbone}")

        head_dim = min(64, seq_dim)
        aux_head_dim = min(32, max(16, seq_dim // 2))

        # Frame-level forgery localization head
        self.frame_head = nn.Sequential(
            nn.Linear(seq_dim, head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_dim, 1),
        )

        # Track-level identity match head (uses quality-weighted identity signals + sequence summary)
        self.id_head = nn.Sequential(
            nn.Linear(seq_dim + 4, aux_head_dim),
            nn.GELU(),
            nn.Linear(aux_head_dim, 1),
        )

        # Track-level 3-class subtype head: [REAL, IDENTITY_SWAP, REENACTMENT]
        self.type_head = nn.Sequential(
            nn.Linear(seq_dim + 3, aux_head_dim),
            nn.GELU(),
            nn.Linear(aux_head_dim, 3),
        )

    def _apply_reference_dropout(self, id_feats: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        """During training, randomly zero out reference signals [0:3] with p=0.5 per tracklet."""
        if not self.training or self.ref_dropout_prob <= 0.0:
            return id_feats
        B = id_feats.shape[0]
        drop_mask = torch.rand((B, 1, 1), device=id_feats.device) < self.ref_dropout_prob
        out = id_feats.clone()
        out[:, :, :3] = torch.where(drop_mask, torch.zeros_like(out[:, :, :3]), out[:, :, :3])
        return out

    def forward(
        self,
        z_cls: torch.Tensor,
        logits_bin: torch.Tensor,
        logits_type: torch.Tensor,
        q_t: torch.Tensor,
        id_feats: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        force_ref_drop: bool = False,
    ) -> dict[str, torch.Tensor]:
        B, T, _ = z_cls.shape
        if mask is None:
            mask = torch.ones((B, T), dtype=torch.bool, device=z_cls.device)

        z_tilde = self.z_proj(z_cls.float())  # (B, T, 64)

        if self.use_frame_diff and T > 1:
            diff = torch.zeros((B, T, 1), dtype=z_tilde.dtype, device=z_tilde.device)
            diff[:, 1:, 0] = torch.norm(z_tilde[:, 1:] - z_tilde[:, :-1], p=2, dim=-1)
        else:
            diff = torch.zeros((B, T, 1), dtype=z_tilde.dtype, device=z_tilde.device)

        if self.use_quality_gate:
            gate = torch.sigmoid(self.quality_gate_mlp(q_t.float()))  # (B, T, 1)
        else:
            gate = torch.ones((B, T, 1), dtype=z_tilde.dtype, device=z_tilde.device)

        forgery_stream = torch.cat([z_tilde, logits_bin.float(), logits_type.float(), diff], dim=-1)
        forgery_gated = forgery_stream * gate

        id_eff = self._apply_reference_dropout(id_feats.float(), mask)
        if force_ref_drop:
            id_eff = id_eff.clone()
            id_eff[:, :, :3] = 0.0

        step_in = torch.cat([forgery_gated, id_eff, q_t.float()], dim=-1)
        h0 = F.gelu(self.in_proj(self.in_norm(step_in)))

        if self.backbone_type == "bigru":
            seq_out, _ = self.seq_net(h0)
        elif self.backbone_type == "tcn":
            seq_out = self.seq_net(h0)
        else:
            pad_mask = ~mask
            seq_out = self.seq_net(h0, src_key_padding_mask=pad_mask)

        frame_logits = self.frame_head(seq_out).squeeze(-1)  # (B, T)

        # Quality-weighted pooling over valid frames
        w = (gate.squeeze(-1) * mask.float()).clamp(min=0.0)
        w_sum = w.sum(dim=1, keepdim=True).clamp(min=1e-6)
        w_norm = (w / w_sum).unsqueeze(-1)  # (B, T, 1)

        pooled_seq = (seq_out * w_norm).sum(dim=1)  # (B, 128)
        pooled_id = (id_eff * w_norm).sum(dim=1)  # (B, 4)
        pooled_type_logits = (logits_type.float() * w_norm).sum(dim=1)  # (B, 3)

        id_match_logit = self.id_head(torch.cat([pooled_seq, pooled_id], dim=-1)).squeeze(-1)
        type_logits = self.type_head(torch.cat([pooled_seq, pooled_type_logits], dim=-1))

        # Track-level top-k / quality-weighted fake logit summary
        frame_probs = torch.sigmoid(frame_logits)
        return {
            "frame_logits": frame_logits,
            "frame_probs": frame_probs,
            "id_match_logit": id_match_logit,
            "type_logits": type_logits,
            "quality_gate": gate.squeeze(-1),
            "effective_has_ref": id_eff[:, 0, 2],
        }

    def save_checkpoint(self, path: Path | str, meta: Optional[dict] = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "z_dim": self.z_dim,
                "proj_dim": self.proj_dim,
                "hidden_dim": self.hidden_dim,
                "backbone": self.backbone_type,
                "use_quality_gate": self.use_quality_gate,
                "use_frame_diff": self.use_frame_diff,
                "ref_dropout_prob": self.ref_dropout_prob,
            },
            "state_dict": self.state_dict(),
            "meta": meta or {},
        }
        torch.save(payload, p)
        return p

    @classmethod
    def load_checkpoint(cls, path: Path | str, map_location: str = "cpu") -> tuple["TrackTempoNet", dict]:
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        model = cls(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"], strict=True)
        return model, ckpt.get("meta", {})


class TempoLoss(nn.Module):
    """L_Tempo = L_BCE + 0.5*L_Dice + 0.05*BoundaryAwareTV + 0.3*L_id + 0.2*L_type."""

    def __init__(
        self,
        dice_weight: float = 0.5,
        tv_weight: float = 0.05,
        id_weight: float = 0.3,
        type_weight: float = 0.2,
    ) -> None:
        super().__init__()
        self.dice_weight = float(dice_weight)
        self.tv_weight = float(tv_weight)
        self.id_weight = float(id_weight)
        self.type_weight = float(type_weight)

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        y_frame: torch.Tensor,
        mask: torch.Tensor,
        y_id: Optional[torch.Tensor] = None,
        y_type: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        logits = outputs["frame_logits"]
        probs = outputs["frame_probs"]
        m = mask.float()
        denom = m.sum().clamp(min=1.0)

        bce_raw = F.binary_cross_entropy_with_logits(logits, y_frame.float(), reduction="none")
        l_bce = (bce_raw * m).sum() / denom

        # Soft Dice over valid frames (computed per sample then averaged over positive/mixed tracks)
        p_m = probs * m
        y_m = y_frame.float() * m
        inter = (p_m * y_m).sum(dim=1)
        union = p_m.sum(dim=1) + y_m.sum(dim=1)
        has_pos = y_m.sum(dim=1) > 0
        if has_pos.any():
            dice_scores = (2.0 * inter[has_pos] + 1e-4) / (union[has_pos] + 1e-4)
            l_dice = (1.0 - dice_scores).mean()
        else:
            l_dice = logits.sum() * 0.0

        # Boundary-aware total variation: penalize jitter within constant-label regions
        if logits.shape[1] > 1:
            valid_pairs = (mask[:, 1:] & mask[:, :-1]).float()
            same_label = (1.0 - torch.abs(y_frame[:, 1:].float() - y_frame[:, :-1].float())).clamp(min=0.0)
            tv = torch.abs(probs[:, 1:] - probs[:, :-1]) * same_label * valid_pairs
            l_tv = tv.sum() / valid_pairs.sum().clamp(min=1.0)
        else:
            l_tv = logits.sum() * 0.0

        loss = l_bce + self.dice_weight * l_dice + self.tv_weight * l_tv

        l_id = logits.sum() * 0.0
        if self.id_weight > 0.0 and y_id is not None:
            has_ref = outputs["effective_has_ref"] > 0.5
            valid_id = has_ref & (y_id >= 0)
            if valid_id.any():
                l_id = F.binary_cross_entropy_with_logits(
                    outputs["id_match_logit"][valid_id],
                    y_id[valid_id].float(),
                )
                loss = loss + self.id_weight * l_id

        l_type = logits.sum() * 0.0
        if self.type_weight > 0.0 and y_type is not None:
            valid_type = y_type >= 0
            if valid_type.any():
                l_type = F.cross_entropy(outputs["type_logits"][valid_type], y_type[valid_type].long())
                loss = loss + self.type_weight * l_type

        metrics = {
            "loss_total": float(loss.detach().item()),
            "loss_bce": float(l_bce.detach().item()),
            "loss_dice": float(l_dice.detach().item()),
            "loss_tv": float(l_tv.detach().item()),
            "loss_id": float(l_id.detach().item()),
            "loss_type": float(l_type.detach().item()),
        }
        return loss, metrics
