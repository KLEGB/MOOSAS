"""Planar surface ownership shared by the Energy and airflow thermal models."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import shapely

from ..transform.geometry.geos import Projection, Vector
from ..transform.geometry.polygon import planar_surface
from ..utils.constant import geom


@dataclass(frozen=True)
class ResolvedElementGeometry:
    """Validated planar decomposition of a host surface and its attached openings."""

    footprint: shapely.Geometry
    opaque: shapely.Geometry
    apertures: dict[str, shapely.Geometry]
    gross_shell: shapely.Geometry
    opaque_raw: shapely.Geometry
    diagnostics: tuple[str, ...] = ()


@lru_cache(maxsize=512)
def _room_region(geometry):
    """Regularize area only; touching legacy holes leave nonphysical linework."""
    return planar_surface(geometry)


def surface_projection(center, normal):
    """Use a metric orthonormal frame even for almost horizontal surfaces.

    Projection's legacy automatic horizontal-plane shortcut can select global
    X for a tilted normal. That nonorthogonal basis distorts UV area, although
    inverse-transformed radiation rings retain their true physical area.
    """
    normal = np.asarray(normal, dtype=float)
    projection = Projection(Vector(center), Vector(normal))
    normal = np.asarray(projection.axisZ, dtype=float)
    axis_x = np.asarray(projection.axisX, dtype=float)
    component = float(np.dot(axis_x, normal))
    if abs(component) <= 1e-12:
        return projection
    axis_x = axis_x - component * normal
    axis_x /= np.linalg.norm(axis_x)
    return Projection(Vector(center), Vector(normal), Vector(axis_x))


def height_band(footprint, projection, lo, hi):
    """Clip a UV surface to world Z limits, retaining its original holes."""
    if footprint.is_empty:
        return shapely.GeometryCollection()
    x0, y0, x1, y1 = footprint.bounds
    vertices = [np.array(p, float) for p in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]
    a, b = float(projection.axisX[2]), float(projection.axisY[2])
    origin = float(projection.origin.array[2])
    for height, sign in ((lo, 1.), (hi, -1.)):
        clipped = []
        for start, end in zip(vertices, vertices[1:] + vertices[:1]):
            u = sign * (a * start[0] + b * start[1] + origin - height)
            v = sign * (a * end[0] + b * end[1] + origin - height)
            if u >= 0:
                clipped.append(start)
            if (u >= 0) != (v >= 0):
                clipped.append(start + (end - start) * u / (u - v))
        vertices = clipped
        if len(vertices) < 3:
            return shapely.GeometryCollection()
    return shapely.intersection(footprint, shapely.Polygon(vertices))


def space_elevation_bounds(space, cache=None):
    """Return (lo, hi) Z bounds from actual floor/ceiling slabs when present.

    MoosasSpace.level may reflect an attached unsplit multi-storey wall's lower
    elevation rather than the room's own floor slab, and MoosasSpace.topLevel
    omits ceiling.offset. Prefer actual slab face Z coordinates when available.
    """
    key = id(space)
    if cache is not None and key in cache:
        return cache[key]
    lo = None
    hi = None
    for attr, is_floor in (('floor', True), ('ceiling', False)):
        slab = getattr(space, attr, None)
        faces = getattr(slab, 'face', ()) if slab is not None else ()
        if not faces:
            continue
        zs = []
        for face in np.asarray(faces, dtype=object).flatten():
            geom_obj = getattr(face, 'face', face)
            if geom_obj is None:
                continue
            for part in np.asarray(geom_obj, dtype=object).flatten():
                if part is not None:
                    coords = shapely.get_coordinates(part, include_z=True)
                    if len(coords):
                        zs.append(coords[:, 2])
        if zs:
            values = np.concatenate(zs)
            if is_floor:
                lo = float(np.min(values))
            else:
                hi = float(np.max(values))
    if lo is None:
        lo = float(space.level)
    if hi is None:
        hi = float(space.topLevel)
    else:
        # Dropped soffit ceilings (negative ceiling.offset) lie below the
        # storey topLevel; do not clip valid single-storey walls/windows there.
        hi = max(hi, float(space.topLevel))
    bounds = (lo, hi)
    if cache is not None:
        cache[key] = bounds
    return bounds


def _wall_trace_patch(region, footprint, projection, center, xy_normal, tangent, span, lo, hi, distances):
    polygons = []
    for distance in distances:
        shift = xy_normal * distance
        line = shapely.LineString((center[:2] + shift - span * tangent, center[:2] + shift + span * tangent))
        crossing = shapely.intersection(line, region)
        min_seg = max(1e-6, 5.0 * abs(distance)) if abs(distance) > 1e-6 else 1e-12
        for segment in shapely.get_parts(crossing):
            if shapely.get_dimensions(segment) != 1:
                continue
            xy = shapely.get_coordinates(segment)
            if len(xy) < 2 or np.linalg.norm(xy[0] - xy[-1]) <= min_seg:
                continue
            a, b = xy[0] - shift, xy[-1] - shift
            quad = shapely.Polygon(((a[0], a[1], lo), (b[0], b[1], lo), (b[0], b[1], hi), (a[0], a[1], hi)))
            polygons.append(shapely.force_2d(projection.toUV(quad)))
    if not polygons:
        return shapely.GeometryCollection()
    patch = shapely.intersection(footprint, shapely.union_all(polygons))
    return patch if patch.area > 1e-12 else shapely.GeometryCollection()


def owner_extent(space, projection, normal, center, footprint, *, height_bounds=None):
    """Intersect a surface plane with a room's vertical footprint extrusion."""
    if footprint.is_empty or footprint.area <= 1e-12:
        return shapely.GeometryCollection()
    region = _room_region(space.force_2d())
    footprint = shapely.set_precision(footprint, 0)
    if abs(normal[2]) > .999999:
        world = shapely.force_3d(region, z=float(center[2]))
        uv = shapely.force_2d(projection.toUV(world))
        patch = shapely.intersection(footprint, shapely.buffer(uv, 1e-6, join_style='mitre'))
        if patch.area < footprint.area - 1e-4:
            fallback = shapely.intersection(footprint, shapely.buffer(uv, 1.5 * geom.POINT_PRECISION, join_style='mitre'))
            if fallback.area > patch.area + 1e-6:
                patch = fallback
        return patch
    lo, hi = space_elevation_bounds(space, height_bounds)
    lo -= 1e-6
    hi += 1e-6
    if abs(normal[2]) > 1e-6:
        # General planar intersection with the room's footprint extrusion.
        # XY is an invertible affine map of UV for any nonvertical plane.
        # This covers both real inclined slabs and tiny legacy wall tilt.
        from shapely.affinity import affine_transform
        basis = np.column_stack((projection.axisX[:2], projection.axisY[:2]))
        inverse = np.linalg.inv(basis)
        offset = -inverse @ projection.origin.array[:2]

        def tilted_patch(buf):
            uv = affine_transform(
                shapely.buffer(region, buf, join_style='mitre'),
                [inverse[0, 0], inverse[0, 1], inverse[1, 0], inverse[1, 1], offset[0], offset[1]],
            )
            p = shapely.intersection(footprint, uv)
            return shapely.GeometryCollection() if p.is_empty else height_band(p, projection, lo, hi)

        patch = tilted_patch(1e-6)
        if patch.area < footprint.area - 1e-4:
            for buf in (5e-5, 2e-4, 5e-4, 1.5 * geom.POINT_PRECISION):
                candidate = tilted_patch(buf)
                if candidate.area > patch.area + 1e-5:
                    patch = candidate
                if patch.area > 1e-4 or footprint.area - patch.area <= 1e-4:
                    break
        return patch
    tangent = np.array([-normal[1], normal[0]])
    span = max(footprint.bounds[2] - footprint.bounds[0], footprint.bounds[3] - footprint.bounds[1]) * 2 + 10
    # Offset the line, not the room. Buffering touching holes creates phantom
    # ownership along their shared edge; curved micron buffers also triggered
    # zero-length GEOS overlay edges in legacy files. All traces are projected
    # back onto the original surface plane before taking their union.
    xy_normal = normal[:2] / np.linalg.norm(normal[:2])
    patch = _wall_trace_patch(region, footprint, projection, center, xy_normal, tangent, span, lo, hi, (0., 1e-6, -1e-6))
    if patch.area < footprint.area - 1e-4:
        # space.force_2d() is quantized to POINT_PRECISION (1 mm). Oblique 3D
        # walls routinely sit 0.05-0.4 mm outside the snapped 2D room ring.
        # Probe progressively wider offsets only when the 1 um trace misses area,
        # filtering out perpendicular stub crossings shorter than 5 * distance.
        best = patch
        for dist in (5e-5, 2e-4, 5e-4, 1.0e-3, 1.6e-3):
            candidate = _wall_trace_patch(
                region, footprint, projection, center, xy_normal, tangent, span, lo, hi, (dist, -dist)
            )
            if not candidate.is_empty:
                merged = planar_surface(shapely.union(best, candidate)) if not best.is_empty else candidate
                if merged.area > best.area + 1e-6:
                    best = merged
                if best.area > 1e-4 and (dist >= 5e-4 or footprint.area - best.area <= 1e-4):
                    break
        patch = best
    return patch if patch.area > 1e-12 else shapely.GeometryCollection()


def partition_adjacency(zone_id, own, neighbors, *, strip_width=1e-6):
    """Return (neighbor ID, patch) pairs, using None for exposed area."""
    parts = []
    covered = shapely.GeometryCollection()
    for owner, extent in neighbors:
        region = planar_surface(extent)
        if region.area <= 1e-7:
            continue
        overlap = shapely.intersection(covered, region) if not covered.is_empty else covered
        # Energy buffers footprints by one micrometre (or sub-millimetre snapped
        # wall tolerances). Remove the resulting numerical strips once, but
        # reject real overlap between neighbors.
        tolerance = strip_width * (region.length + covered.length) + 1e-10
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


def _flatten_geometry_faces(element):
    raw = getattr(element, 'face', None)
    if raw is None:
        return []
    return [f for f in np.asarray(raw, dtype=object).flatten() if f is not None]


def resolve_planar_element_geometry(
    element,
    projection,
    normal,
    center,
    *,
    active_owner_ids=None,
    all_active_space_ids=None,
    owner_z_bounds=None,
    sibling_wall_shapes=(),
):
    """Resolve gross footprint, net opaque area, and attached apertures in UV.

    Handles all source representations cleanly:
    - Gross wall polygons enclosing openings;
    - Net wall polygons with interior ``holes``;
    - Multi-part hole-free net walls forming a hole only after union;
    - Edge-notched / floor-to-ceiling openings via verified coplanar union;
    - Chained/stacked sibling openings sharing one lintel host via iterative
      connected-component growth.
    """
    normal = np.asarray(normal, dtype=float)
    n_len = float(np.linalg.norm(normal))
    if n_len > 1e-12:
        normal = normal / n_len
    center = np.asarray(center, dtype=float).reshape(3)

    faces_3d = _flatten_geometry_faces(element)
    uv_parts = [p for face in faces_3d for p in shapely.get_parts(planar_surface(projection.toUV(face)))]
    opaque_raw = planar_surface(shapely.union_all(uv_parts)) if uv_parts else shapely.GeometryCollection()
    # Close interior holes AFTER unioning multi-part faces so U-arch + sill
    # representations (e.g. two hole-free polygons around one window) are filled.
    if opaque_raw.is_empty:
        gross_shell = shapely.GeometryCollection()
    else:
        shells = [shapely.Polygon(p.exterior) for p in shapely.get_parts(opaque_raw) if p.geom_type == 'Polygon']
        gross_shell = planar_surface(shapely.union_all(shells)) if shells else shapely.GeometryCollection()

    sibling_shapes = [s for s in sibling_wall_shapes if s is not None and not s.is_empty]
    sibling_opaque = planar_surface(shapely.union_all(sibling_shapes)) if sibling_shapes else shapely.GeometryCollection()

    diagnostics = []
    openings = list(getattr(element, 'glazingElement', ()))
    admitted_shapes = {}
    pending_candidates = []
    tol = 2.5 * geom.POINT_PRECISION
    min_contact_len = 0.01

    active_owners = {str(v) for v in active_owner_ids} if active_owner_ids is not None else None
    all_active = {str(v) for v in all_active_space_ids} if all_active_space_ids is not None else None

    for opening in openings:
        uid = str(opening.Uid)
        o_faces = _flatten_geometry_faces(opening)
        if not o_faces:
            admitted_shapes[uid] = shapely.GeometryCollection()
            continue
        o_uv = [planar_surface(projection.toUV(f)) for f in o_faces]
        raw_shape = planar_surface(shapely.union_all(o_uv))
        if raw_shape.is_empty or raw_shape.area <= 1e-10:
            admitted_shapes[uid] = shapely.GeometryCollection()
            continue

        declared_spaces = [str(v) for v in getattr(opening, 'space', ())]
        if all_active is not None and declared_spaces:
            o_active = set(declared_spaces) & all_active
            if not o_active:
                admitted_shapes[uid] = shapely.GeometryCollection()
                diagnostics.append(f'{uid}: excluded opening owned only by non-thermal void space')
                continue
            owner_ok = (active_owners is None) or o_active.issubset(active_owners)
        else:
            owner_ok = True

        coord_chunks = [shapely.get_coordinates(f, include_z=True) for f in o_faces]
        coords_3d = np.vstack(coord_chunks) if coord_chunks else np.empty((0, 3))
        plane_offset = float(np.max(np.abs((coords_3d - center) @ normal))) if len(coords_3d) else 0.0
        o_norm_raw = getattr(opening, 'normal', None)
        if o_norm_raw is not None:
            o_norm = np.asarray(o_norm_raw, dtype=float).reshape(-1)
            on_len = float(np.linalg.norm(o_norm))
            cos_angle = abs(float(np.dot(o_norm / on_len, normal))) if on_len > 1e-12 else 1.0
        else:
            cos_angle = 1.0

        # Guard against unsplit multi-storey windows protruding past the host
        # wall's owning storey elevation band into an adjacent room above/below.
        if abs(normal[2]) < 0.5 and owner_z_bounds is not None:
            z_lo, z_hi = owner_z_bounds
            clipped_shape = planar_surface(height_band(raw_shape, projection, z_lo - 0.002, z_hi + 0.002))
            loss = raw_shape.area - clipped_shape.area
            if loss > max(1e-4, 1e-3 * raw_shape.area):
                diagnostics.append(
                    f'{uid}: clipped {loss:.4f} m2 protruding outside owner storey elevation [{z_lo:.3f}, {z_hi:.3f}]'
                )
        else:
            clipped_shape = raw_shape

        if clipped_shape.is_empty or clipped_shape.area <= 1e-10:
            admitted_shapes[uid] = shapely.GeometryCollection()
            continue

        # Never let an opening protruding beyond a narrow wall overlap an
        # adjacent coplanar wall of the same space.
        inside_part = (
            planar_surface(shapely.intersection(clipped_shape, gross_shell))
            if not gross_shell.is_empty
            else shapely.GeometryCollection()
        )
        outside_part = (
            planar_surface(shapely.difference(clipped_shape, gross_shell))
            if not gross_shell.is_empty
            else clipped_shape
        )
        if not sibling_opaque.is_empty and not outside_part.is_empty:
            sib_ov = shapely.area(shapely.intersection(outside_part, sibling_opaque))
            if sib_ov > 1e-5:
                diagnostics.append(
                    f'{uid}: clipped {sib_ov:.4f} m2 overlapping adjacent coplanar wall'
                )
                outside_part = planar_surface(shapely.difference(outside_part, sibling_opaque))
                clipped_shape = planar_surface(shapely.union(inside_part, outside_part))

        if outside_part.area <= max(1e-6, 1e-4 * max(clipped_shape.area, 1e-9)):
            # Already fully inside host gross shell (gross wall or closed hole).
            # Curb-mounted horizontal skylights can sit 0.5-1.5 m above the slab.
            in_shell_max_offset = 2.0 if abs(normal[2]) >= 0.5 else 0.25
            if cos_angle >= 0.95 and plane_offset <= in_shell_max_offset:
                admitted_shapes[uid] = clipped_shape
            else:
                admitted_shapes[uid] = shapely.GeometryCollection()
                diagnostics.append(
                    f'{uid}: rejected non-coplanar opening on host {element.Uid} '
                    f'(offset={plane_offset:.4f} m, cos={cos_angle:.4f})'
                )
            continue

        mostly_inside = inside_part.area > 0.5 * clipped_shape.area
        max_offset = 0.05 if mostly_inside else 0.02
        min_cos = 0.99 if mostly_inside else 0.995
        if not owner_ok:
            admitted_shapes[uid] = inside_part if inside_part.area > 1e-7 else shapely.GeometryCollection()
            diagnostics.append(f'{uid}: opening owner mismatch on host {element.Uid}; kept enclosed portion only')
        elif plane_offset > max_offset or cos_angle < min_cos:
            admitted_shapes[uid] = inside_part if inside_part.area > 1e-7 else shapely.GeometryCollection()
            diagnostics.append(
                f'{uid}: rejected non-coplanar protrusion on host {element.Uid} '
                f'(offset={plane_offset:.4f} m, cos={cos_angle:.4f})'
            )
        else:
            pending_candidates.append((uid, clipped_shape, inside_part))

    # Iterative connected-component growth so chained sibling openings (e.g.
    # inset door touching a curtain glazing attached to a lintel wall) are
    # admitted strictly along verified coplanar boundary contacts.
    admitted_footprint = gross_shell
    while pending_candidates:
        next_pending = []
        progressed = False
        host_buf = (
            admitted_footprint.buffer(tol, join_style='mitre')
            if not admitted_footprint.is_empty
            else shapely.GeometryCollection()
        )
        for uid, cand_shape, inside_part in pending_candidates:
            attached = False
            if not admitted_footprint.is_empty:
                if inside_part.area > 1e-6 or shapely.area(shapely.intersection(admitted_footprint, cand_shape)) > 1e-6:
                    attached = True
                elif admitted_footprint.distance(cand_shape) <= tol:
                    contact_len = shapely.length(shapely.intersection(host_buf, cand_shape.boundary))
                    if contact_len >= min_contact_len:
                        attached = True
            if attached:
                admitted_shapes[uid] = cand_shape
                admitted_footprint = planar_surface(shapely.union(admitted_footprint, cand_shape))
                host_buf = admitted_footprint.buffer(tol, join_style='mitre')
                progressed = True
            else:
                next_pending.append((uid, cand_shape, inside_part))
        pending_candidates = next_pending
        if not progressed:
            break

    for uid, cand_shape, _ in pending_candidates:
        dist = float(admitted_footprint.distance(cand_shape)) if not admitted_footprint.is_empty else float('inf')
        admitted_shapes[uid] = (
            planar_surface(shapely.intersection(admitted_footprint, cand_shape))
            if not admitted_footprint.is_empty
            else shapely.GeometryCollection()
        )
        diagnostics.append(f'{uid}: opening detached from host {element.Uid} (dist={dist:.4f} m)')

    footprint = admitted_footprint
    claimed = shapely.GeometryCollection()
    apertures = {}
    for opening in openings:
        uid = str(opening.Uid)
        candidate = admitted_shapes.get(uid, shapely.GeometryCollection())
        ap = (
            planar_surface(shapely.intersection(footprint, candidate))
            if not footprint.is_empty and not candidate.is_empty
            else shapely.GeometryCollection()
        )
        if not ap.is_empty and not claimed.is_empty:
            ov = shapely.area(shapely.intersection(ap, claimed))
            if ov > max(1e-5, 1e-4 * ap.area):
                diagnostics.append(f'{uid}: clipped {ov:.4f} m2 overlapping sibling opening on host {element.Uid}')
            if ov > 0:
                ap = planar_surface(shapely.difference(ap, claimed))
        apertures[uid] = ap
        if not ap.is_empty:
            claimed = planar_surface(shapely.union(claimed, ap))

    # Preserve unattached architectural holes in opaque_raw; never manufacture opaque mass.
    opaque = (
        planar_surface(shapely.difference(opaque_raw, claimed))
        if not opaque_raw.is_empty and not claimed.is_empty
        else opaque_raw
    )
    return ResolvedElementGeometry(
        footprint=footprint,
        opaque=opaque,
        apertures=apertures,
        gross_shell=gross_shell,
        opaque_raw=opaque_raw,
        diagnostics=tuple(diagnostics),
    )

