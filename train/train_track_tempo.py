"""Local CPU training of TrackTempoNet sequence variants on cached .npz tracklets."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from data_tools.splits import DFD_TRAIN_ACTORS, DFD_VAL_ACTORS, parse_dfd_filename, parse_ffpp_identity
from src.config import CACHE_ROOT, OUTPUTS_DIR, TRACK_TEMPO_MODELS_DIR
from src.models.track_tempo import TempoLoss, TrackTempoNet
from src.perception.arcface import compute_identity_signals


def _load_track_from_npz(npz_path: Path, tid: int) -> dict[str, np.ndarray]:
    p = f"t{int(tid)}_"
    with np.load(npz_path, allow_pickle=False) as d:
        out = {
            "fps": float(d["fps"]),
            "total_frames": int(d["total_frames"]),
            "frame_indices": d[p + "frame_indices"].astype(np.int32),
            "timestamps": d[p + "timestamps"].astype(np.float32),
            "bboxes": d[p + "bboxes"].astype(np.float32),
            "min_sides": d[p + "min_sides"].astype(np.float32),
            "q_t": d[p + "q_t"].astype(np.float32),
            "z_cls": d[p + "z_cls"].astype(np.float32),
            "logits_bin": d[p + "logits_bin"].astype(np.float32),
            "logits_type": d[p + "logits_type"].astype(np.float32),
            "id_jitter": d[p + "id_jitter"].astype(np.float32),
            "e_mean": d[p + "e_mean"].astype(np.float32),
            "is_fg": d[p + "is_fg"].astype(bool),
        }
        if p + "e_t" in d:
            out["e_t"] = d[p + "e_t"].astype(np.float32)
    return out


def _get_all_tids(npz_path: Path) -> list[int]:
    with np.load(npz_path, allow_pickle=False) as d:
        return [int(x) for x in d["track_ids"]]


class TrackTempoDataset(Dataset):
    """Mixed FF++ (pure + background + online spliced) & DFD 4-quadrant tracklet dataset."""

    def __init__(
        self,
        ffpp_items: list[dict[str, Any]],
        ffpp_pair_lookup: dict[tuple[str, str], dict[str, Any]],
        dfd_items: list[dict[str, Any]],
        dfd_refs_by_actor: dict[str, list[dict[str, Any]]],
        max_len: int = 96,
        seed: int = 42,
        samples_per_epoch: int = 6000,
    ) -> None:
        self.ffpp_items = ffpp_items
        self.ffpp_pair_lookup = ffpp_pair_lookup
        self.dfd_items = dfd_items
        self.dfd_refs_by_actor = dfd_refs_by_actor
        self.dfd_actors = sorted(dfd_refs_by_actor.keys())
        self.max_len = max_len
        self.base_seed = seed
        self.samples_per_epoch = samples_per_epoch
        self._rng: Optional[np.random.Generator] = None

        # Filter manipulable FF++ items that have a matching original track for online splicing
        self.splice_pool = [
            it for it in ffpp_items
            if it["method"] != "original" and it["is_fg"] and ("original", it["clip"].split("_")[0]) in ffpp_pair_lookup
        ]

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _pad_or_crop(self, arr: np.ndarray, T_target: int) -> np.ndarray:
        T = arr.shape[0]
        if T >= T_target:
            return arr[:T_target]
        pad_shape = (T_target - T,) + arr.shape[1:]
        return np.concatenate([arr, np.zeros(pad_shape, dtype=arr.dtype)], axis=0)

    def _build_online_splice(self, rng: np.random.Generator) -> dict[str, Any]:
        fake_it = self.splice_pool[int(rng.integers(0, len(self.splice_pool)))]
        orig_it = self.ffpp_pair_lookup[("original", fake_it["clip"].split("_")[0])]
        f_trk = _load_track_from_npz(fake_it["npz_path"], fake_it["tid"])
        r_trk = _load_track_from_npz(orig_it["npz_path"], orig_it["tid"])

        T = min(len(f_trk["z_cls"]), len(r_trk["z_cls"]), self.max_len)
        if T < 12:
            return self._pack_single(fake_it, y_val=1.0, y_id=-1.0, y_type=fake_it["type_id"], rng=rng)

        seg_len = int(rng.integers(max(4, T // 5), max(6, int(T * 0.55))))
        s = int(rng.integers(2, max(3, T - seg_len - 1)))
        e = min(T - 2, s + seg_len - 1)

        w = np.zeros((T,), dtype=np.float32)
        w[s : e + 1] = 1.0
        fade = min(5, max(2, (e - s + 1) // 3))
        for k in range(fade):
            a = 0.5 * (1.0 - math.cos(math.pi * (k + 0.5) / fade))
            w[s + k] = a
            w[e - k] = a

        w1 = w[:, None]
        z = (1.0 - w1) * r_trk["z_cls"][:T] + w1 * f_trk["z_cls"][:T]
        z = z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-8)
        lb = (1.0 - w1) * r_trk["logits_bin"][:T] + w1 * f_trk["logits_bin"][:T]
        lt = (1.0 - w1) * r_trk["logits_type"][:T] + w1 * f_trk["logits_type"][:T]
        qt = (1.0 - w1) * r_trk["q_t"][:T] + w1 * f_trk["q_t"][:T]
        jit = (1.0 - w) * r_trk["id_jitter"][:T] + w * f_trk["id_jitter"][:T]

        id_feats = np.zeros((T, 4), dtype=np.float32)
        id_feats[:, 3] = jit
        y_frame = (w >= 0.5).astype(np.float32)
        return {
            "T": T,
            "z_cls": z,
            "logits_bin": lb,
            "logits_type": lt,
            "q_t": qt,
            "id_feats": id_feats,
            "y_frame": y_frame,
            "y_id": -1.0,
            "y_type": int(fake_it["type_id"]),
        }

    def _pack_single(
        self,
        it: dict[str, Any],
        y_val: float,
        y_id: float,
        y_type: int,
        rng: np.random.Generator,
        ref_bank: Optional[np.ndarray] = None,
    ) -> dict[str, Any]:
        trk = _load_track_from_npz(it["npz_path"], it["tid"])
        T = min(len(trk["z_cls"]), self.max_len)
        e_seq = trk.get("e_t")
        if e_seq is not None and len(e_seq) >= T:
            id_feats = compute_identity_signals(e_seq[:T], ref_bank)
        else:
            id_feats = np.zeros((T, 4), dtype=np.float32)
            id_feats[:, 3] = trk["id_jitter"][:T]
        return {
            "T": T,
            "z_cls": trk["z_cls"][:T],
            "logits_bin": trk["logits_bin"][:T],
            "logits_type": trk["logits_type"][:T],
            "q_t": trk["q_t"][:T],
            "id_feats": id_feats,
            "y_frame": np.full((T,), y_val, dtype=np.float32),
            "y_id": float(y_id),
            "y_type": int(y_type),
        }

    def _build_dfd_quadrant(self, rng: np.random.Generator) -> dict[str, Any]:
        it = self.dfd_items[int(rng.integers(0, len(self.dfd_items)))]
        target_actor = it["target_actor"]
        q_scene = it["scene"]
        y_val = 1.0 if it["is_fake"] else 0.0
        y_type = 1 if it["is_fake"] else 0

        # 50% positive target portrait match (cross-scene same actor), 50% unrelated actor
        pick_same = bool(rng.random() < 0.5)
        ref_bank = None
        y_id = -1.0
        if pick_same and target_actor in self.dfd_refs_by_actor:
            cands = [r for r in self.dfd_refs_by_actor[target_actor] if r["scene"] != q_scene]
            if cands:
                ref_it = cands[int(rng.integers(0, len(cands)))]
                ref_trk = _load_track_from_npz(ref_it["npz_path"], ref_it["tid"])
                ref_bank = ref_trk["e_mean"][None, :]
                y_id = 1.0
        if ref_bank is None and len(self.dfd_actors) > 1:
            other_actors = [a for a in self.dfd_actors if a != target_actor]
            other = other_actors[int(rng.integers(0, len(other_actors)))]
            cands = self.dfd_refs_by_actor[other]
            ref_it = cands[int(rng.integers(0, len(cands)))]
            ref_trk = _load_track_from_npz(ref_it["npz_path"], ref_it["tid"])
            ref_bank = ref_trk["e_mean"][None, :]
            y_id = 0.0

        return self._pack_single(it, y_val=y_val, y_id=y_id, y_type=y_type, rng=rng, ref_bank=ref_bank)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self._rng is None:
            self._rng = np.random.default_rng(self.base_seed + idx * 31)
        p = float(self._rng.random())
        if p < 0.35 and self.dfd_items:
            sample = self._build_dfd_quadrant(self._rng)
        elif p < 0.65 and self.splice_pool:
            sample = self._build_online_splice(self._rng)
        else:
            it = self.ffpp_items[int(self._rng.integers(0, len(self.ffpp_items)))]
            # Real background tracks in fake videos have label 0
            y_val = 1.0 if (it["method"] != "original" and it["is_fg"]) else 0.0
            y_type = int(it["type_id"]) if y_val > 0.5 else 0
            sample = self._pack_single(it, y_val=y_val, y_id=-1.0, y_type=y_type, rng=self._rng)

        T = sample["T"]
        mask = np.zeros((self.max_len,), dtype=bool)
        mask[:T] = True
        return {
            "z_cls": self._pad_or_crop(sample["z_cls"], self.max_len),
            "logits_bin": self._pad_or_crop(sample["logits_bin"], self.max_len),
            "logits_type": self._pad_or_crop(sample["logits_type"], self.max_len),
            "q_t": self._pad_or_crop(sample["q_t"], self.max_len),
            "id_feats": self._pad_or_crop(sample["id_feats"], self.max_len),
            "y_frame": self._pad_or_crop(sample["y_frame"], self.max_len),
            "mask": mask,
            "y_id": np.float32(sample["y_id"]),
            "y_type": np.int64(sample["y_type"]),
        }


def build_local_track_index(npz_root: Path) -> dict[str, Any]:
    """Read track_index.json and index FF++ & DFD tracklets by split."""
    idx_path = npz_root / "track_index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"Missing {idx_path}. Complete Phase 2 cloud cache transfer first.")
    records = json.loads(idx_path.read_text(encoding="utf-8"))

    ffpp_train_items: list[dict[str, Any]] = []
    ffpp_train_pair_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    dfd_train_items: list[dict[str, Any]] = []
    dfd_train_refs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    dfd_val_items: list[dict[str, Any]] = []
    dfd_val_refs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    spliced_val_items: list[dict[str, Any]] = []

    for r in records:
        npz_p = npz_root / r["track_npz"]
        if not npz_p.is_file():
            continue
        tids = _get_all_tids(npz_p)
        if not tids:
            continue

        ds, sp, method, clip = r["dataset"], r["split"], r["method"], r["clip"]
        if ds == "ffpp" and sp == "train":
            id_info = parse_ffpp_identity(method, clip)
            type_id = 0 if method == "original" else (1 if id_info["forgery_type"] == "IDENTITY_SWAP" else 2)
            for tid in tids:
                trk = _load_track_from_npz(npz_p, tid)
                fg_ratio = float(trk["is_fg"].mean()) if len(trk["is_fg"]) else 0.0
                is_fg = fg_ratio >= 0.5
                item = {
                    "npz_path": npz_p,
                    "tid": tid,
                    "method": method,
                    "clip": clip,
                    "is_fg": is_fg,
                    "type_id": type_id,
                }
                ffpp_train_items.append(item)
                if method == "original" and is_fg:
                    ffpp_train_pair_lookup[("original", clip)] = item
        elif ds == "dfd" and sp in ("train", "val"):
            info = parse_dfd_filename(clip)
            main_tid = tids[0]
            item = {
                "npz_path": npz_p,
                "tid": main_tid,
                "clip": clip,
                "is_fake": bool(info["is_fake"]),
                "target_actor": info["target_portrait_actor"],
                "scene": info["scene"],
            }
            if info["target_portrait_actor"] in DFD_TRAIN_ACTORS and sp == "train":
                dfd_train_items.append(item)
                if not info["is_fake"]:
                    dfd_train_refs[info["target_portrait_actor"]].append(item)
            elif info["target_portrait_actor"] in DFD_VAL_ACTORS:
                dfd_val_items.append(item)
                if not info["is_fake"]:
                    dfd_val_refs[info["target_portrait_actor"]].append(item)
        elif ds == "spliced" and sp == "val":
            spliced_val_items.append({
                "npz_path": npz_p,
                "tid": tids[0],
                "spliced_meta": r.get("spliced_meta", {}),
            })

    return {
        "ffpp_train_items": ffpp_train_items,
        "ffpp_train_pair_lookup": ffpp_train_pair_lookup,
        "dfd_train_items": dfd_train_items,
        "dfd_train_refs": dfd_train_refs,
        "dfd_val_items": dfd_val_items,
        "dfd_val_refs": dfd_val_refs,
        "spliced_val_items": spliced_val_items,
    }


@torch.inference_mode()
def evaluate_validation(
    model: TrackTempoNet,
    spliced_val: list[dict[str, Any]],
    dfd_val: list[dict[str, Any]],
    dfd_val_refs: dict[str, list[dict[str, Any]]],
) -> dict[str, float]:
    model.eval()
    all_y, all_p = [], []
    for it in spliced_val:
        trk = _load_track_from_npz(it["npz_path"], it["tid"])
        meta = it["spliced_meta"]
        ts = trk["timestamps"]
        y_f = ((ts >= meta.get("t_start", 0.0)) & (ts <= meta.get("t_end", 0.0))).astype(np.float32)
        T = len(ts)
        id_f = np.zeros((1, T, 4), dtype=np.float32)
        id_f[0, :, 3] = trk["id_jitter"]
        out = model(
            torch.from_numpy(trk["z_cls"][None, ...]),
            torch.from_numpy(trk["logits_bin"][None, ...]),
            torch.from_numpy(trk["logits_type"][None, ...]),
            torch.from_numpy(trk["q_t"][None, ...]),
            torch.from_numpy(id_f),
        )
        p = out["frame_probs"][0].numpy()
        all_y.append(y_f)
        all_p.append(p)

    frame_f1 = 0.0
    if all_y:
        yv = np.concatenate(all_y)
        pv = (np.concatenate(all_p) >= 0.5).astype(np.float32)
        frame_f1 = float(f1_score(yv, pv, zero_division=0))

    # Quick DFD val identity AUROC
    id_y, id_s = [], []
    val_actors = sorted(dfd_val_refs.keys())
    for idx, it in enumerate(dfd_val):
        trk = _load_track_from_npz(it["npz_path"], it["tid"])
        ta = it["target_actor"]
        cands = [r for r in dfd_val_refs.get(ta, []) if r["scene"] != it["scene"]]
        if not cands or len(val_actors) < 2:
            continue
        for match_lbl, r_actor in ((1, ta), (0, [a for a in val_actors if a != ta][idx % (len(val_actors) - 1)])):
            pool = [r for r in dfd_val_refs[r_actor] if r["scene"] != it["scene"]] or dfd_val_refs[r_actor]
            ref_trk = _load_track_from_npz(pool[0]["npz_path"], pool[0]["tid"])
            e_seq = trk.get("e_t", np.repeat(trk["e_mean"][None, :], len(trk["z_cls"]), axis=0))
            id_f = compute_identity_signals(e_seq, ref_trk["e_mean"][None, :])
            out = model(
                torch.from_numpy(trk["z_cls"][None, ...]),
                torch.from_numpy(trk["logits_bin"][None, ...]),
                torch.from_numpy(trk["logits_type"][None, ...]),
                torch.from_numpy(trk["q_t"][None, ...]),
                torch.from_numpy(id_f[None, ...]),
            )
            id_y.append(match_lbl)
            id_s.append(float(torch.sigmoid(out["id_match_logit"][0]).item()))

    id_auc = float(roc_auc_score(id_y, id_s)) if len(set(id_y)) > 1 else 0.5
    return {"val_frame_f1": round(frame_f1, 4), "val_id_auroc": round(id_auc, 4), "score": round(0.6 * frame_f1 + 0.4 * id_auc, 4)}


def train_variant(
    variant_name: str,
    backbone: str,
    use_quality_gate: bool,
    use_frame_diff: bool,
    index_data: dict[str, Any],
    out_dir: Path,
    epochs: int = 12,
    batch_size: int = 32,
) -> dict[str, Any]:
    torch.manual_seed(42)
    t0 = time.time()
    ds = TrackTempoDataset(
        ffpp_items=index_data["ffpp_train_items"],
        ffpp_pair_lookup=index_data["ffpp_train_pair_lookup"],
        dfd_items=index_data["dfd_train_items"],
        dfd_refs_by_actor=index_data["dfd_train_refs"],
        max_len=96,
        seed=42,
        samples_per_epoch=4800,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)

    model = TrackTempoNet(
        z_dim=768,
        proj_dim=64,
        hidden_dim=64,
        backbone=backbone,
        use_quality_gate=use_quality_gate,
        use_frame_diff=use_frame_diff,
        ref_dropout_prob=0.50,
    )
    loss_fn = TempoLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    best_score = -1.0
    best_metrics = {}
    ckpt_path = out_dir / f"track_tempo_{variant_name}.pt"

    for ep in range(epochs):
        model.train()
        total_loss = 0.0
        steps = 0
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            out = model(
                batch["z_cls"],
                batch["logits_bin"],
                batch["logits_type"],
                batch["q_t"],
                batch["id_feats"],
                mask=batch["mask"],
            )
            loss, _ = loss_fn(out, batch["y_frame"], batch["mask"], y_id=batch["y_id"], y_type=batch["y_type"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total_loss += float(loss.detach().item())
            steps += 1
        sched.step()

        val_m = evaluate_validation(model, index_data["spliced_val_items"], index_data["dfd_val_items"], index_data["dfd_val_refs"])
        print(
            f"[{variant_name}] Ep {ep+1:2d}/{epochs} | loss={total_loss/max(steps,1):.4f} | "
            f"val_F1={val_m['val_frame_f1']:.4f} | val_id_AUC={val_m['val_id_auroc']:.4f}",
            flush=True,
        )
        if val_m["score"] > best_score:
            best_score = val_m["score"]
            best_metrics = {**val_m, "best_epoch": ep + 1}
            model.save_checkpoint(ckpt_path, meta={"variant": variant_name, **best_metrics})

    return {
        "variant": variant_name,
        "backbone": backbone,
        "use_quality_gate": use_quality_gate,
        "use_frame_diff": use_frame_diff,
        "seconds": round(time.time() - t0, 1),
        "ckpt_path": str(ckpt_path),
        **best_metrics,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz-root", type=Path, default=CACHE_ROOT / "npz")
    p.add_argument("--out-dir", type=Path, default=TRACK_TEMPO_MODELS_DIR)
    p.add_argument("--epochs", type=int, default=12)
    args = p.parse_args()

    index_data = build_local_track_index(args.npz_root)
    print(
        f"Indexed: FF++ train={len(index_data['ffpp_train_items'])}, DFD train={len(index_data['dfd_train_items'])}, "
        f"spliced val={len(index_data['spliced_val_items'])}, DFD val={len(index_data['dfd_val_items'])}",
        flush=True,
    )

    variants = [
        ("bigru_full", "bigru", True, True),
        ("tcn_full", "tcn", True, True),
        ("transformer_full", "transformer", True, True),
        ("bigru_no_qgate", "bigru", False, True),
        ("bigru_no_diff", "bigru", True, False),
    ]
    summary = []
    for vname, bb, qg, fd in variants:
        summary.append(train_variant(vname, bb, qg, fd, index_data, args.out_dir, epochs=args.epochs))

    (OUTPUTS_DIR / "exp2_temporal_loc").mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "exp2_temporal_loc" / "track_tempo_training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
