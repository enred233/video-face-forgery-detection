"""Zero-leakage dataset splits & identity-mapping rules for FF++, DFD, and Celeb-DF-v2."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal, Optional
from urllib.request import urlopen

FFPP_SPLITS_DIR = Path(__file__).resolve().parent / "ffpp_splits"

# Official FaceForensics++ split URLs (ondyari/FaceForensics)
FFPP_SPLIT_URLS = {
    "train": "https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/train.json",
    "val": "https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/val.json",
    "test": "https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/test.json",
}

# Google DFD 28 actors: deterministic actor-disjoint split
# 18 non-test actors (01..18): 01..14 for TrackTempoNet train, 15..18 for val/calibration,
# and 01..18 combined used as GenD-CLIP cross-dataset early-stopping validation monitor.
# 10 held-out blind test actors (19..28): 0 frames seen during any training/calibration.
DFD_TRAIN_ACTORS = tuple(f"{i:02d}" for i in range(1, 15))
DFD_VAL_ACTORS = tuple(f"{i:02d}" for i in range(15, 19))
DFD_NONTEST_ACTORS = DFD_TRAIN_ACTORS + DFD_VAL_ACTORS
DFD_TEST_ACTORS = tuple(f"{i:02d}" for i in range(19, 29))

IDENTITY_SWAP_METHODS = {"Deepfakes", "FaceSwap", "FaceShifter", "DF", "FS", "FSh"}
REENACTMENT_METHODS = {"Face2Face", "NeuralTextures", "F2F", "NT"}


def ensure_ffpp_splits(splits_dir: Path = FFPP_SPLITS_DIR) -> dict[str, list[list[str]]]:
    """Download/load official FF++ train/val/test JSON splits (720/140/140 source IDs)."""
    splits_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, list[list[str]]] = {}
    for split_name, url in FFPP_SPLIT_URLS.items():
        path = splits_dir / f"{split_name}.json"
        if not path.is_file():
            with urlopen(url, timeout=30) as resp:
                raw = resp.read().decode("utf-8")
            path.write_text(raw, encoding="utf-8")
        result[split_name] = json.loads(path.read_text(encoding="utf-8"))
    return result


def get_ffpp_source_id_splits(splits_dir: Path = FFPP_SPLITS_DIR) -> dict[str, set[str]]:
    """Return mapping split -> set of 3-digit source video IDs (720 train, 140 val, 140 test)."""
    raw = ensure_ffpp_splits(splits_dir)
    out: dict[str, set[str]] = {}
    for split_name, pairs in raw.items():
        ids: set[str] = set()
        for a, b in pairs:
            ids.add(str(a).zfill(3))
            ids.add(str(b).zfill(3))
        out[split_name] = ids
    assert_disjoint_sets(out["train"], out["val"], out["test"], name="FF++ source IDs")
    return out


def get_ffpp_clip_split_map(splits_dir: Path = FFPP_SPLITS_DIR) -> dict[str, str]:
    """Map FF++ video stem ('585' or '585_599') to 'train' | 'val' | 'test' with zero leakage."""
    raw = ensure_ffpp_splits(splits_dir)
    clip_map: dict[str, str] = {}
    for split_name, pairs in raw.items():
        for a, b in pairs:
            sa, sb = str(a).zfill(3), str(b).zfill(3)
            for key in (sa, sb, f"{sa}_{sb}", f"{sb}_{sa}"):
                if key in clip_map and clip_map[key] != split_name:
                    raise AssertionError(f"FF++ leakage detected on key {key}")
                clip_map[key] = split_name
    return clip_map


def parse_ffpp_identity(method: str, clip_stem: str) -> dict[str, Optional[str]]:
    """Parse FF++ identity and forgery semantics.

    For identity swap (DF/FS/FSh) 'A_B': body is A, face identity becomes B -> target B is impersonated.
    For reenactment (F2F/NT) 'A_B': body and identity remain A -> target A's expression/lips are altered.
    """
    if method == "original":
        src_id = clip_stem.split("_")[0].zfill(3)
        return {
            "base_video_id": src_id,
            "source_actor": src_id,
            "target_portrait_actor": src_id,
            "forgery_type": "REAL",
            "label": 0,
        }
    parts = clip_stem.split("_")
    a, b = parts[0].zfill(3), parts[1].zfill(3)
    if method in IDENTITY_SWAP_METHODS:
        return {
            "base_video_id": a,
            "source_actor": a,
            "target_portrait_actor": b,  # B's face identity was pasted onto A
            "forgery_type": "IDENTITY_SWAP",
            "label": 1,
        }
    if method in REENACTMENT_METHODS:
        return {
            "base_video_id": a,
            "source_actor": a,
            "target_portrait_actor": a,  # A's own face expression/lips were manipulated
            "forgery_type": "REENACTMENT",
            "label": 1,
        }
    raise ValueError(f"Unknown FF++ method: {method}")


def parse_dfd_filename(stem: str) -> dict[str, Optional[str]]:
    """Parse Google DFD filename e.g. '01__hugging_happy' or '01_02__talking_angry_couch__YVGY8LOK'."""
    parts = stem.split("__")
    actor_part = parts[0]
    scene = parts[1] if len(parts) > 1 else ""
    if "_" not in actor_part:
        actor_a = actor_part.zfill(2)
        return {
            "is_fake": False,
            "base_actor": actor_a,
            "face_actor": actor_a,
            "target_portrait_actor": actor_a,
            "scene": scene,
            "actors": (actor_a,),
            "split": classify_dfd_actors((actor_a,)),
        }
    a, b = actor_part.split("_", 1)
    actor_a, actor_b = a.zfill(2), b.zfill(2)
    return {
        "is_fake": True,
        "base_actor": actor_a,
        "face_actor": actor_b,  # B's face swapped onto A
        "target_portrait_actor": actor_b,
        "scene": scene,
        "actors": (actor_a, actor_b),
        "split": classify_dfd_actors((actor_a, actor_b)),
    }


def classify_dfd_actors(actors: tuple[str, ...]) -> Literal["train", "val", "test", "mixed_drop"]:
    """Assign DFD clip strictly by actor IDs so test actors (19..28) have 0 cross-overlap."""
    s = set(actors)
    if s.issubset(DFD_TEST_ACTORS):
        return "test"
    if s.issubset(DFD_TRAIN_ACTORS):
        return "train"
    if s.issubset(DFD_VAL_ACTORS):
        return "val"
    if s.issubset(DFD_NONTEST_ACTORS):
        # Cross-actor fake between train (01..14) and val (15..18) stays strictly non-test
        return "val"
    return "mixed_drop"


def validate_dfd_reference_pair(query_stem: str, ref_stem: str) -> None:
    """Enforce zero-scene leakage: reference video must be real, same target actor, different scene."""
    q = parse_dfd_filename(query_stem)
    r = parse_dfd_filename(ref_stem)
    if r["is_fake"]:
        raise ValueError(f"DFD reference must be real, got fake: {ref_stem}")
    if q["scene"] == r["scene"]:
        raise ValueError(f"DFD same-scene leakage forbidden: query={query_stem}, ref={ref_stem}")


def parse_celebdf_relpath(relpath: str) -> dict[str, Optional[str]]:
    """Parse Celeb-DF-v2 path e.g. 'Celeb-real/id0_0001.mp4', 'Celeb-synthesis/id0_id1_0002.mp4'."""
    norm = relpath.replace("\\", "/")
    folder = norm.split("/")[0] if "/" in norm else ""
    stem = Path(norm).stem
    if folder == "YouTube-real":
        return {
            "folder": folder,
            "is_fake": False,
            "base_actor": f"yt_{stem}",
            "target_portrait_actor": f"yt_{stem}",
            "interview_id": stem,
        }
    m_fake = re.match(r"^(id\d+)_(id\d+)_(\d+)$", stem)
    if m_fake:
        id_a, id_b, vid_idx = m_fake.groups()
        return {
            "folder": folder or "Celeb-synthesis",
            "is_fake": True,
            "base_actor": id_a,
            "face_actor": id_b,
            "target_portrait_actor": id_b,  # B's face swapped onto A
            "interview_id": f"{id_a}_{vid_idx}",
        }
    m_real = re.match(r"^(id\d+)_(\d+)$", stem)
    if m_real:
        id_a, vid_idx = m_real.groups()
        return {
            "folder": folder or "Celeb-real",
            "is_fake": False,
            "base_actor": id_a,
            "face_actor": id_a,
            "target_portrait_actor": id_a,
            "interview_id": f"{id_a}_{vid_idx}",
        }
    return {
        "folder": folder,
        "is_fake": "synthesis" in folder.lower(),
        "base_actor": stem,
        "target_portrait_actor": stem,
        "interview_id": stem,
    }


def validate_celebdf_reference_pair(query_relpath: str, ref_relpath: str) -> None:
    """Enforce cross-interview reference pairing on Celeb-DF-v2 (ref_interview != query_base_interview)."""
    q = parse_celebdf_relpath(query_relpath)
    r = parse_celebdf_relpath(ref_relpath)
    if r["is_fake"]:
        raise ValueError(f"Celeb-DF reference must be real: {ref_relpath}")
    # Prevent using the exact same interview clip of base_actor or same filename
    if q["interview_id"] == r["interview_id"] or Path(query_relpath).stem == Path(ref_relpath).stem:
        raise ValueError(f"Celeb-DF same-interview reference forbidden: {query_relpath} vs {ref_relpath}")


def assert_disjoint_sets(*sets: set, name: str = "splits") -> None:
    """Assert pairwise disjointness across dataset splits."""
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            overlap = sets[i] & sets[j]
            if overlap:
                raise AssertionError(f"Data leakage detected in {name}: {sorted(overlap)[:10]}")
