"""Planar surface ownership shared by the Energy and airflow thermal models."""
from functools import lru_cache

import shapely

from ..transform.geometry.polygon import planar_surface


@lru_cache(maxsize=512)
def _room_region(geometry):
    """Regularize area only; touching legacy holes leave nonphysical linework."""
    return planar_surface(geometry)


def partition_adjacency(zone_id, own, neighbors):
    """Return (neighbor ID, patch) pairs, using None for exposed area."""
    parts = []
    covered = shapely.GeometryCollection()
    for owner, extent in neighbors:
        region = planar_surface(extent)
        if region.area <= 1e-7:
            continue
        overlap = shapely.intersection(covered, region) if not covered.is_empty else covered
        # Energy buffers footprints by one micrometre. Remove the resulting
        # numerical strips once, but reject real overlap between neighbors.
        tolerance = 1e-6 * (region.length + covered.length) + 1e-10
        if overlap.area > max(1e-5, tolerance):
            raise ValueError(f'{zone_id}: overlapping boundary owners need disjoint source geometry')
        if overlap.area:
            region = shapely.difference(region, covered)
        if region.area <= 1e-7:
            continue
        if covered.is_empty and own.area - region.area < 1e-5:
            region = own
        parts.append((owner, region))
        covered = shapely.union(covered, region)
    remainder = shapely.difference(own, covered)
    if remainder.area > 1e-5:
        parts.append((None, remainder))
    return parts
