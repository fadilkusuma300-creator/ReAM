from __future__ import annotations

import json
import math
import re
from pathlib import Path

from .data import read_jsonl, write_jsonl
from .geospatial import SourceInventory, attach_split_margins, known_category, normalized_name, ordered_neighbors

FIELD = re.compile(r"COL\s+([^\s]+)\s+VAL\s+(.*?)(?=\s+COL\s+[^\s]+\s+VAL\s+|$)")


def parse_serialized_entity(text: str):
    raw = {k.lower(): v.strip() for k, v in FIELD.findall(text)}
    def val(*names):
        for name in names:
            x = raw.get(name.lower())
            if x and x.upper() != 'NULL':
                return x
        return None
    def number(x, limit):
        try:
            n = float(x)
        except (TypeError, ValueError):
            return None
        return n if math.isfinite(n) and abs(n) <= limit else None
    return {
        'entity_id': val('entity_id', 'id'), 'name': val('name'), 'address': val('address'),
        'postal_code': val('postalCode', 'postal_code', 'zip'), 'category': val('category', 'categories'),
        'lat': number(val('latitude', 'lat'), 90), 'lon': number(val('longitude', 'lon', 'lng'), 180),
        'neighbors': [], 'spatial_neighbor_count': None,
    }


def convert_pair_file(pair_path: str | Path, output_path: str | Path, city: str, source_pair: str,
                      left_inventory=None, right_inventory=None):
    """Convert a single official partition. Each inventory represents a complete city/source."""
    if (left_inventory is None) != (right_inventory is None):
        raise ValueError('Supply both left and right inventories together')
    inventories = ([SourceInventory(read_jsonl(path)) for path in (left_inventory, right_inventory)]
                   if left_inventory is not None else [])
    rows = []
    with Path(pair_path).open('r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 3:
                raise ValueError(f'Expected two tab-separated entities and a label at line {idx+1}')
            left, right = (parse_serialized_entity(col) for col in parts[:2])
            for inv, rec in zip(inventories, (left, right)):
                inv.attach(rec)
            category = (left.get('spatial_category') or left.get('category') or
                        right.get('spatial_category') or right.get('category') or 'default')
            rows.append({'id': f'{city}-{source_pair}-{idx}', 'city': city, 'source_pair': source_pair,
                         'label': int(parts[-1]), 'left': left, 'right': right, 'category_key': category})
    attach_split_margins(rows)
    write_jsonl(output_path, rows)
    return len(rows)


def attach_neighbors(jsonl_path: str | Path, neighbors_json: str | Path, output_path: str | Path):
    """Import Geo-ER's prefiltered neighbor lists when a full inventory is unavailable."""
    rows = read_jsonl(jsonl_path)
    neighbors = json.loads(Path(neighbors_json).read_text(encoding='utf-8'))
    if len(rows) != len(neighbors):
        raise ValueError('Pair and neighbor files must have the same row count and order')
    for row, n in zip(rows, neighbors):
        for side, i in (('left', '1'), ('right', '2')):
            rec = row[side]
            if rec.get('density_context') is not None:
                raise ValueError('Inventory-built neighborhoods already exist for this partition')
            if n.get('name'+i) and normalized_name(n['name'+i]) != normalized_name(rec.get('name')):
                raise ValueError(f'Neighbor alignment mismatch for {row.get("id")} ({side})')
            names, distances = n['neigh'+i], n['dist'+i]
            categories = n.get('category'+i, [None] * len(names))
            if len(names) != len(distances) or len(names) != len(categories):
                raise ValueError(f'Neighbor arrays have different lengths for {row.get("id")} ({side})')
            rec['neighbors'] = ordered_neighbors({'name': name, 'category': known_category(cat), 'distance_m': dist}
                                                  for name, cat, dist in zip(names, categories, distances))
            rec['spatial_neighbor_count'] = None
    write_jsonl(output_path, rows)
