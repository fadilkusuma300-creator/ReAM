from __future__ import annotations

import json
import math
import re
import hashlib
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .geospatial import coordinates, haversine_m, known_category, ordered_neighbors, RADIUS_M

NULL = "[NULL]"
TEXT_FIELDS = ("name", "address", "postal_code", "category")
NUMERIC_RE = re.compile(r"\d+")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def serialize_record(record: dict[str, Any]) -> str:
    """Renders one entity as `[COL_NAME] value ...` so the encoder sees which column a value came from."""
    pieces = []
    for field in TEXT_FIELDS:
        value = record.get(field)
        # A missing field keeps its column marker and carries the NULL token, so absence is visible.
        pieces.extend([f"[COL_{field.upper()}]", str(value) if value not in (None, "") else NULL])
    return " ".join(pieces)


def serialize_pair(example: dict[str, Any]) -> str:
    return f"{serialize_record(example['left'])} [SEP] {serialize_record(example['right'])}"


def branch_availability(example: dict[str, Any]):
    """Returns the [text, spatial, neighborhood] availability mask; unavailable branches are excluded from fusion."""
    left, right = example["left"], example["right"]
    text = any(left.get(f) not in (None, "") or right.get(f) not in (None, "") for f in TEXT_FIELDS)
    spatial = all(coordinates(x) is not None for x in (left, right))
    neighborhood = bool(ordered_neighbors(left.get("neighbors"))) and bool(ordered_neighbors(right.get("neighbors")))
    return np.array([text, spatial, neighborhood], dtype=np.float32)


def text_quality(example: dict[str, Any], valid_tokens: int, truncated: bool) -> np.ndarray:
    """Text quality descriptors: coverage, token count, numeric availability, house-number conflict, postal-code conflict, truncation."""
    left, right = example["left"], example["right"]
    values = [(left.get(f), right.get(f)) for f in TEXT_FIELDS]
    coverage = sum(v not in (None, "") for pair in values for v in pair) / 8.0
    numeric_available = float(any(NUMERIC_RE.search(str(v)) for pair in values for v in pair if v not in (None, "")))
    house_conflict = 0.0
    lnum = NUMERIC_RE.search(str(left.get("address") or ""))
    rnum = NUMERIC_RE.search(str(right.get("address") or ""))
    if lnum and rnum:
        house_conflict = float(lnum.group(0) != rnum.group(0))
    postal_conflict = 0.0
    if left.get("postal_code") not in (None, "") and right.get("postal_code") not in (None, ""):
        postal_conflict = float(str(left["postal_code"]) != str(right["postal_code"]))
    return np.array([coverage, float(valid_tokens), numeric_available, house_conflict, postal_conflict, float(truncated)], dtype=np.float32)


def spatial_features(example: dict[str, Any], typical_scale_m: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    left, right = example["left"], example["right"]
    lxy, rxy = coordinates(left), coordinates(right)
    if lxy is None or rxy is None:
        return np.zeros(8, dtype=np.float32), np.zeros(6, dtype=np.float32)
    d = haversine_m(*lxy, *rxy)
    counts = [rec.get('spatial_neighbor_count') for rec in (left, right)]
    has_l, has_r = (c is not None for c in counts)
    dl, dr = ((c or 0) / (math.pi * RADIUS_M**2) for c in counts)
    both = has_l and has_r
    margin = example.get('nearest_candidate_margin_m')
    has_margin = margin is not None
    rel = d / max(float(typical_scale_m), 1e-6)
    main = [math.log1p(d), dl, dr, margin or 0, rel, has_l, has_r, has_margin]
    quality = [rel, margin or 0, (dl + dr)/2 if both else 0, abs(dl-dr) if both else 0, both, has_margin]
    return np.array(main, dtype=np.float32), np.array(quality, dtype=np.float32)


def neighborhood_quality(example: dict[str, Any], effective_ratio: float = 0.0) -> np.ndarray:
    left, right = (ordered_neighbors(example[side].get('neighbors')) for side in ('left', 'right'))
    lc, rc = (Counter(c for n in neighbors if (c := known_category(n.get('category'))) is not None)
              for neighbors in (left, right))
    nl, nr = sum(lc.values()), sum(rc.values())
    diff = (0.5 * sum(abs(lc[k]/nl - rc[k]/nr) for k in lc.keys() | rc.keys()) if nl and nr else 0.0)
    asymmetry = abs(len(left) - len(right)) / (math.pi * RADIUS_M**2)
    return np.array([min(len(left), len(right)), asymmetry, effective_ratio, diff,
                     nl/max(len(left), 1), nr/max(len(right), 1)], dtype=np.float32)


def spatial_category_key(example):
    if 'category_key' in example:
        return str(example['category_key'] or 'default')
    return str(example['left'].get('category') or example['right'].get('category') or 'default')


class PairDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]]):
        self.rows = rows
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        return self.rows[index]


class ReAMCollator:
    def __init__(self, tokenizer, max_length=128, max_neighbors=15, max_neighbor_chars=64, typical_scales=None, text_standardizer=None, spatial_feature_standardizer=None, spatial_quality_standardizer=None, neighborhood_standardizer=None):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_neighbors = max_neighbors
        self.max_neighbor_chars = max_neighbor_chars
        self.typical_scales = typical_scales or {}
        self.text_standardizer = text_standardizer
        self.spatial_feature_standardizer = spatial_feature_standardizer
        self.spatial_quality_standardizer = spatial_quality_standardizer
        self.neighborhood_standardizer = neighborhood_standardizer

    def _neighbor_tensor(self, record):
        neighbors = ordered_neighbors(record.get("neighbors"), limit=self.max_neighbors)
        chars = torch.zeros(self.max_neighbors, self.max_neighbor_chars, dtype=torch.long)
        categories = torch.zeros(self.max_neighbors, dtype=torch.long)
        distances = torch.ones(self.max_neighbors, dtype=torch.float32)
        mask = torch.zeros(self.max_neighbors, dtype=torch.bool)
        for i, n in enumerate(neighbors):
            name = str(n.get("name") or "").lower()[: self.max_neighbor_chars]
            # Byte-level character ids, shifted by one so index 0 stays reserved for padding.
            ids = [min(ord(ch), 255) + 1 for ch in name]
            if ids:
                chars[i, :len(ids)] = torch.tensor(ids)
            # Category strings are open-vocabulary, so they are hashed into a fixed-size embedding table.
            category = known_category(n.get("category"))
            if category is not None:
                categories[i] = (int.from_bytes(hashlib.blake2b(category.encode("utf-8"), digest_size=4).digest(), "big") % 4095) + 1
            # Normalized to [0, 1], matching the RBF centers in NeighborhoodBranch.
            distances[i] = min(float(n.get("distance_m", 500.0)) / 500.0, 1.0)
            mask[i] = True
        return chars, categories, distances, mask

    def __call__(self, batch):
        text = [serialize_pair(ex) for ex in batch]
        full = self.tokenizer(text, padding=False, truncation=False, verbose=False)["input_ids"]
        tokens = self.tokenizer(text, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
        text_q, spatial_x, spatial_q, neigh_q, avail = [], [], [], [], []
        lchars, lcats, ldists, lmasks, rchars, rcats, rdists, rmasks = [], [], [], [], [], [], [], []
        for i, ex in enumerate(batch):
            valid = int(tokens["attention_mask"][i].sum())
            text_q.append(text_quality(ex, valid, len(full[i]) > self.max_length))
            category_key = spatial_category_key(ex)
            scale = self.typical_scales.get(category_key, self.typical_scales.get("default", 100.0))
            sx, sq = spatial_features(ex, scale)
            spatial_x.append(sx); spatial_q.append(sq); neigh_q.append(neighborhood_quality(ex)); avail.append(branch_availability(ex))
            a = self._neighbor_tensor(ex["left"]); b = self._neighbor_tensor(ex["right"])
            for store, val in zip((lchars, lcats, ldists, lmasks), a): store.append(val)
            for store, val in zip((rchars, rcats, rdists, rmasks), b): store.append(val)
        def std(x, scaler):
            x = np.asarray(x, dtype=np.float32)
            return scaler.transform(x) if scaler is not None else x
        return {
            "input_ids": tokens["input_ids"], "attention_mask": tokens["attention_mask"],
            "token_type_ids": tokens.get("token_type_ids"),
            "text_quality": torch.tensor(std(text_q, self.text_standardizer)),
            "spatial_features": torch.tensor(std(spatial_x, self.spatial_feature_standardizer)),
            "spatial_quality": torch.tensor(std(spatial_q, self.spatial_quality_standardizer)),
            "neighborhood_quality": torch.tensor(std(neigh_q, self.neighborhood_standardizer)),
            "availability": torch.tensor(np.asarray(avail), dtype=torch.float32),
            "left_neighbor_chars": torch.stack(lchars), "left_neighbor_categories": torch.stack(lcats), "left_neighbor_distances": torch.stack(ldists), "left_neighbor_mask": torch.stack(lmasks),
            "right_neighbor_chars": torch.stack(rchars), "right_neighbor_categories": torch.stack(rcats), "right_neighbor_distances": torch.stack(rdists), "right_neighbor_mask": torch.stack(rmasks),
            "labels": torch.tensor([float(ex["label"]) for ex in batch], dtype=torch.float32),
            "ids": [ex.get("id", str(i)) for i, ex in enumerate(batch)],
        }

class DegradedPairDataset(Dataset):
    """Builds a training view by degrading each row.

    The view depends only on (seed, epoch, index), so it is stable within an epoch regardless of shuffling.
    """
    def __init__(self, rows, degrader, seed: int = 13):
        self.rows = rows
        self.degrader = degrader
        self.seed = int(seed)
        self.epoch = 0
    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        import random
        n_operations = None
        if isinstance(index, tuple):
            index, n_operations = index
        row = self.rows[index]
        rng = random.Random((self.seed + 1) * 1_000_003 + self.epoch * 97_409 + index)
        view, kinds = self.degrader.training_view(row, rng, n_operations)
        view["id"] = row.get("id", str(index))
        view["degradation"] = kinds
        return view
