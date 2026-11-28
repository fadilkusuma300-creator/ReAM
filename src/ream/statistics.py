from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.neighbors import BallTree

from .data import branch_availability, text_quality, spatial_features, neighborhood_quality, serialize_pair, spatial_category_key
from .geospatial import coordinates, entity_key, known_category, EARTH_RADIUS_M


def fit_typical_scales(rows):
    """Pool within-city, within-source nearest-neighbor distances from training entities."""
    groups = defaultdict(dict)
    for row in rows:
        for side in ('left', 'right'):
            rec = row[side]
            xy = coordinates(rec)
            if xy is None:
                continue
            cat = known_category(rec.get('spatial_category') or rec.get('category')) or 'default'
            group = (row.get('city'), row.get('source_pair'), side, cat)
            groups[group][entity_key(rec)] = xy
    by_category = defaultdict(list)
    for (_, _, _, category), points in groups.items():
        if len(points) < 2:
            continue
        xy = np.radians(list(points.values()))
        distances, _ = BallTree(xy, metric='haversine').query(xy, k=2)
        by_category[category].extend(distances[:, 1] * EARTH_RADIUS_M)
    scales = {k: float(np.median(v)) for k, v in by_category.items()}
    all_values = [x for vals in by_category.values() for x in vals]
    scales['default'] = float(np.median(all_values)) if all_values else 100.0
    return scales


# Raw missing-value placeholders are excluded when fitting and map to zero after centering.
# Keys are descriptor indices, values are columns that must be observed (or have >0 coverage).
_OBSERVATION_COLUMNS = {
    'text_quality': {},
    'spatial_features': {1: [5], 2: [6], 3: [7]},
    'spatial_quality': {1: [5], 2: [4], 3: [4]},
    'neighborhood_quality': {3: [4, 5]},
}


def _mean_std(values, name, available):
    x = np.asarray(values, dtype=np.float64)
    if not len(x):
        raise ValueError('Cannot fit feature statistics on an empty training partition')
    mean, std = np.zeros(x.shape[1]), np.ones(x.shape[1])
    for col in range(x.shape[1]):
        mask = available.copy()
        for required in _OBSERVATION_COLUMNS[name].get(col, []):
            mask &= x[:, required] > 0
        if mask.any():
            mean[col] = x[mask, col].mean()
            spread = x[mask, col].std()
            std[col] = spread if spread > 0 else 1.0
    return {'mean': mean.tolist(), 'std': std.tolist()}


def fit_statistics(rows, tokenizer, max_length=128):
    scales = fit_typical_scales(rows)
    blocks = {name: [] for name in _OBSERVATION_COLUMNS}
    avail = []
    for row in rows:
        length = len(tokenizer(serialize_pair(row), truncation=False, verbose=False)['input_ids'])
        blocks['text_quality'].append(text_quality(row, min(length, max_length), length > max_length))
        cat = spatial_category_key(row)
        sx, sq = spatial_features(row, scales.get(cat, scales['default']))
        blocks['spatial_features'].append(sx)
        blocks['spatial_quality'].append(sq)
        blocks['neighborhood_quality'].append(neighborhood_quality(row))
        avail.append(branch_availability(row))
    if not avail:
        raise ValueError('Cannot fit feature statistics on an empty training partition')
    available = np.asarray(avail, dtype=bool)
    branch = {'text_quality': 0, 'spatial_features': 1, 'spatial_quality': 1, 'neighborhood_quality': 2}
    return {'feature_schema': 1, 'typical_scales': scales,
            **{name: _mean_std(values, name, available[:, branch[name]]) for name, values in blocks.items()}}


def save_statistics(stats, path):
    Path(path).write_text(json.dumps(stats, indent=2), encoding='utf-8')


def load_statistics(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


class FrozenStandardizer:
    def __init__(self, spec, name):
        self.mean = np.asarray(spec['mean'], dtype=np.float32)
        self.std = np.asarray(spec['std'], dtype=np.float32)
        self.observation_columns = _OBSERVATION_COLUMNS[name]

    def transform(self, values):
        x = np.asarray(values, dtype=np.float32)
        scaled = (x - self.mean) / self.std
        for col, required in self.observation_columns.items():
            scaled[..., col] = np.where((x[..., required] > 0).all(axis=-1), scaled[..., col], 0.0)
        return scaled


def build_collator_statistics(stats):
    if stats.get('feature_schema') != 1:
        raise ValueError('Unsupported feature-statistics schema')
    return {
        'typical_scales': stats['typical_scales'],
        'text_standardizer': FrozenStandardizer(stats['text_quality'], 'text_quality'),
        'spatial_feature_standardizer': FrozenStandardizer(stats['spatial_features'], 'spatial_features'),
        'spatial_quality_standardizer': FrozenStandardizer(stats['spatial_quality'], 'spatial_quality'),
        'neighborhood_standardizer': FrozenStandardizer(stats['neighborhood_quality'], 'neighborhood_quality'),
    }
