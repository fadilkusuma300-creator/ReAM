"""Split-local candidate geometry and source-inventory neighborhoods in metres."""
from __future__ import annotations

import math
from collections import defaultdict
from itertools import chain

import numpy as np
from sklearn.neighbors import BallTree

EARTH_RADIUS_M = 6_371_000.0
RADIUS_M = 500.0
MAX_NEIGHBORS = 15
# A 700 m inventory query covers every 500 m disk within the protocol's 200 m shift.
CONTEXT_RADIUS_M = 700.0


def coordinates(record):
    try:
        lat, lon = float(record['lat']), float(record['lon'])
    except (KeyError, ValueError, TypeError):
        return None
    return (lat, lon) if -90 <= lat <= 90 and -180 <= lon <= 180 else None


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2)**2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2)**2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(max(0.0, min(1.0, a))))


def normalized_name(value):
    return ' '.join(str(value or '').casefold().split())


def known_category(value):
    value = str(value or '').strip()
    return None if value.casefold() in ('', 'null') else value


def entity_key(record):
    ident = record.get('entity_id')
    if ident is not None and str(ident).strip():
        return ('id', str(ident))
    # Official pair files omit IDs. Use the entire observed clean record as its identity.
    return ('signature', normalized_name(record.get('name')), record.get('address'),
            record.get('postal_code'), record.get('category'), coordinates(record))


def ordered_neighbors(neighbors, limit=MAX_NEIGHBORS):
    kept = []
    for n in neighbors or ():
        try:
            distance = float(n['distance_m'])
        except (KeyError, ValueError, TypeError):
            continue
        if 0 <= distance <= RADIUS_M:
            kept.append({**n, 'distance_m': distance})
    kept.sort(key=lambda n: (n['distance_m'], str(n.get('entity_id', '')), str(n.get('name') or '')))
    return kept[:limit]


class SourceInventory:
    """One unlabelled inventory for one city/source. Coordinates use WGS84 degrees."""
    def __init__(self, records):
        self.by_id = {}
        self.by_signature = defaultdict(list)
        self.located = []
        for rec in records:
            ident = str(rec.get('entity_id') if rec.get('entity_id') is not None else '').strip()
            if not ident or ident in self.by_id:
                raise ValueError(f'Inventory entity_id must be nonempty and unique: {ident!r}')
            self.by_id[ident] = rec
            xy = coordinates(rec)
            if xy is None:
                if rec.get('lat') is not None and rec.get('lon') is not None:
                    raise ValueError(f'Invalid inventory coordinates for {ident}')
                continue
            self.located.append((ident, xy))
            self.by_signature[normalized_name(rec.get('name')), xy].append(ident)
        self.tree = (BallTree(np.radians([xy for _, xy in self.located]), metric='haversine')
                     if self.located else None)

    def attach(self, record):
        xy = coordinates(record)
        explicit = record.get('entity_id')
        matches = ([str(explicit)] if explicit is not None and str(explicit) in self.by_id
                   else self.by_signature.get((normalized_name(record.get('name')), xy), []) if explicit is None else [])
        if len(matches) != 1:
            # An ambiguous identity would bias both the density and the top-k neighbor list.
            raise ValueError(f'Cannot uniquely join {record.get("name")!r} at {xy} to inventory; provide entity_id')
        ident = matches[0]
        record['entity_id'] = ident
        focal = self.by_id[ident]
        record['spatial_category'] = known_category(focal.get('category')) or known_category(record.get('category'))
        if xy is None:
            record['spatial_neighbor_count'] = None
            return
        nearby = []
        context = []
        indices = (self.tree.query_radius(np.radians([xy]), r=(CONTEXT_RADIUS_M + 1e-6)/EARTH_RADIUS_M)[0]
                   if self.tree is not None else ())
        for i in indices:
            neighbor_id, point = self.located[i]
            if neighbor_id == ident:
                continue
            context.append(point)
            distance = haversine_m(*xy, *point)
            if distance <= RADIUS_M:
                source = self.by_id[neighbor_id]
                nearby.append({'entity_id': neighbor_id, 'name': source.get('name'),
                               'category': known_category(source.get('category')), 'distance_m': distance})
        record['spatial_neighbor_count'] = len(nearby)
        record['neighbors'] = ordered_neighbors(nearby)
        record['density_context'] = {'origin': xy, 'radius_m': CONTEXT_RADIUS_M, 'points': context}


def refresh_shifted_density(record):
    context = record.get('density_context')
    point = coordinates(record)
    if context and point and haversine_m(*point, *context['origin']) + RADIUS_M <= context['radius_m'] + 1e-6:
        record['spatial_neighbor_count'] = sum(haversine_m(*point, *p) <= RADIUS_M for p in context['points'])
    else:
        record['spatial_neighbor_count'] = None


def refresh_margin(row):
    left, right = coordinates(row['left']), coordinates(row['right'])
    alternatives = row.get('alternative_coordinates')
    if left is None or right is None or alternatives is None:
        row['nearest_candidate_margin_m'] = None
        return
    distances = chain((haversine_m(*left, *p) for p in alternatives['left']),
                      (haversine_m(*right, *p) for p in alternatives['right']))
    nearest = min(distances, default=None)
    row['nearest_candidate_margin_m'] = (nearest - haversine_m(*left, *right) if nearest is not None else None)


def attach_split_margins(rows):
    # Inputs are one official city/source/split. Ground-truth labels are unused.
    indexes = {side: defaultdict(dict) for side in ('left', 'right')}
    for row in rows:
        for side, other in (('left', 'right'), ('right', 'left')):
            target = row[other]
            xy = coordinates(target)
            if xy is not None:
                indexes[side][entity_key(row[side])][entity_key(target)] = xy
    for row in rows:
        alternatives = {}
        for side, other in (('left', 'right'), ('right', 'left')):
            current = entity_key(row[other])
            candidates = indexes[side].get(entity_key(row[side]), {})
            alternatives[side] = sorted({xy for key, xy in candidates.items() if key != current})
        row['alternative_coordinates'] = alternatives
        refresh_margin(row)
