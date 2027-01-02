"""Hourly 5R1C thermal balance used by the airflow simulation layer.

Temperatures are Celsius, heat rates W, conductances W/K, capacities J/K,
and CONTAM airflow matrices kg/s with the outdoor node last.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import chain, combinations
from math import isfinite

import numpy as np
import shapely

from ...utils.constant import afn
from .._surfaces import (
    _room_region,
    owner_extent,
    partition_adjacency,
    resolve_planar_element_geometry,
    space_elevation_bounds,
    surface_projection,
)
from ..contracts import OCCUPANT_SENSIBLE_HEAT_W


@dataclass(frozen=True)
class BalanceParameters:
    air_density_kg_m3: float = 1.2
    air_specific_heat_j_kgk: float = 1000.0
    initial_temperature_c: float = afn.INITIAL_TEMPERATURE_C
    coupling_tolerance_c: float = afn.INTERZONE_TOLERANCE_C
    coupling_max_iterations: int = afn.INTERZONE_MAX_ITERATIONS
    mass_surface_heat_transfer_w_m2k: float = 5.837147956866446
    surface_air_heat_transfer_w_m2k: float = 6.473096806015784
    internal_gain_air_fraction: float = 0.823817896864771
    occupant_sensible_heat_w: float = OCCUPANT_SENSIBLE_HEAT_W

    def __post_init__(self):
        for name, value in self.__dict__.items():
            if not isfinite(float(value)) or (name not in ('initial_temperature_c', 'internal_gain_air_fraction') and float(value) <= 0):
                raise ValueError(f'Invalid balance parameter {name}={value!r}')
        if not 0 <= self.internal_gain_air_fraction <= 1:
            raise ValueError('internal_gain_air_fraction must be in [0, 1]')


@dataclass(frozen=True)
class BalanceState:
    zone_ids: tuple[str, ...]
    ta_c: tuple[float, ...]
    ts_c: tuple[float, ...]
    tm_c: tuple[float, ...]
    cooling_zones: frozenset[str] | None = None  # None without a solved ideal HVAC step
    uncertain_cooling: frozenset[str] = frozenset()  # tail trials disagree


@dataclass(frozen=True)
class VentilationBoundary:
    """Lumped R1 terms: Q_ve = source_w - conductance_w_k * T_air."""
    conductance_w_k: dict[str, float]
    source_w: dict[str, float]

    def __post_init__(self):
        h = {str(k): float(v) for k, v in self.conductance_w_k.items()}
        s = {str(k): float(v) for k, v in self.source_w.items()}
        if h.keys() != s.keys() or any(not isfinite(v) or v < 0 for v in h.values()) \
                or any(not isfinite(v) for v in s.values()):
            raise ValueError('Invalid R1 boundary values or zone mapping')
        if any(h[z] == 0 and s[z] != 0 for z in h):
            raise ValueError('A zero R1 conductance requires a zero source')
        object.__setattr__(self, 'conductance_w_k', h)
        object.__setattr__(self, 'source_w', s)

    @classmethod
    def zero(cls, zone_ids):
        return cls(dict.fromkeys(zone_ids, 0.0), dict.fromkeys(zone_ids, 0.0))

    @classmethod
    def from_mass_flows(cls, incoming, cp_j_kgk=1000.0):
        if not isfinite(float(cp_j_kgk)) or cp_j_kgk <= 0:
            raise ValueError('cp_j_kgk must be positive')
        h, s = {}, {}
        for zone, streams in incoming.items():
            h[str(zone)] = s[str(zone)] = 0.0
            for mass_kg_s, supply_c in streams:
                conductance = float(cp_j_kgk) * float(mass_kg_s)
                if not isfinite(conductance) or conductance < 0 or not isfinite(float(supply_c)):
                    raise ValueError('Invalid mass flow or supply temperature')
                h[str(zone)] += conductance
                s[str(zone)] += conductance * float(supply_c)
        return cls(h, s)

    @classmethod
    def from_ach(cls, volumes_m3, ach, outdoor_temperature_c, rho_kg_m3=1.2, cp_j_kgk=1000.0):
        if isinstance(ach, dict) and set(ach) != set(volumes_m3):
            raise ValueError('ACH and zone volume mappings differ')
        incoming = {}
        for zone, volume in volumes_m3.items():
            value = ach[zone] if isinstance(ach, dict) else ach
            mass = float(rho_kg_m3) * float(volume) * float(value) / afn.TIME_STEP_SECONDS
            incoming[zone] = [(mass, outdoor_temperature_c)]
        return cls.from_mass_flows(incoming, cp_j_kgk)


@dataclass(frozen=True)
class AirflowThermalBoundary:
    """CONTAM directional mass-flow matrix; zones are ordered as zone_ids."""
    zone_ids: tuple[str, ...]
    mass_flow_kg_s: np.ndarray
    cp_j_kgk: float = 1000.0
    mass_balance_tolerance_kg_s: float = afn.MASS_BALANCE_TOLERANCE_KG_S

    def __post_init__(self):
        ids = tuple(map(str, self.zone_ids))
        matrix = np.asarray(self.mass_flow_kg_s, dtype=float).copy()
        if matrix.shape != (len(ids) + 1, len(ids) + 1):
            raise ValueError('AFN matrix must contain one outdoor node after all zones')
        if not np.isfinite(matrix).all() or np.any(matrix < -1e-12):
            raise ValueError('AFN mass flows must be finite and non-negative kg/s')
        matrix[matrix < 0] = 0
        if (len(set(ids)) != len(ids) or not isfinite(float(self.cp_j_kgk))
                or self.cp_j_kgk <= 0 or not isfinite(float(self.mass_balance_tolerance_kg_s))
                or self.mass_balance_tolerance_kg_s < 0):
            raise ValueError('Invalid AFN zone ordering or air specific heat')
        imbalance = matrix[:len(ids), :].sum(1) - matrix[:, :len(ids)].sum(0)
        if np.any(np.abs(imbalance) > self.mass_balance_tolerance_kg_s
                  + 1e-5 * np.maximum(matrix[:len(ids), :].sum(1), matrix[:, :len(ids)].sum(0))):
            raise ValueError(f'AFN matrix violates zone mass balance: max residual {np.max(np.abs(imbalance)):.6g} kg/s')
        object.__setattr__(self, 'zone_ids', ids)
        object.__setattr__(self, 'mass_flow_kg_s', matrix)

    @classmethod
    def from_mass_matrix(cls, zone_ids, mass_flow_kg_s, cp_j_kgk=1000.0,
                         mass_balance_tolerance_kg_s=1e-4):
        return cls(tuple(zone_ids), mass_flow_kg_s, cp_j_kgk, mass_balance_tolerance_kg_s)

    @property
    def conductance_w_k(self):
        n = len(self.zone_ids)
        return {z: float(self.cp_j_kgk * self.mass_flow_kg_s[i].sum()) for i, z in enumerate(self.zone_ids)}

    def source_w(self, outdoor_temperature_c, zone_temperatures_c):
        n = len(self.zone_ids)
        ta = np.asarray(zone_temperatures_c, dtype=float)
        if ta.shape != (n,) or not np.isfinite(ta).all():
            raise ValueError('AFN neighbor temperatures do not match zone order')
        q = self.cp_j_kgk * self.mass_flow_kg_s[:n, :n].T @ ta
        q += self.cp_j_kgk * self.mass_flow_kg_s[n, :n] * float(outdoor_temperature_c)
        return dict(zip(self.zone_ids, map(float, q)))

    def outgoing_m3_h(self, rho_kg_m3=1.2):
        n = len(self.zone_ids)
        return {z: float(self.mass_flow_kg_s[i].sum() * afn.TIME_STEP_SECONDS / rho_kg_m3) for i, z in enumerate(self.zone_ids)}


def _shared_slabs(spaces, groups, selected):
    """Replace whole-face accounting only when several rooms share one side."""
    slabs = {}
    for name, faces in groups.items():
        for side in ('MoosasFloor', 'MoosasCeiling'):
            for face in faces.get(side, ()):
                _, sides = slabs.setdefault(face.Uid, (face, {}))
                sides[name] = side

    split, patches = set(), []
    for slab, sides in slabs.values():
        # Preserve the ordinary single-owner and one-to-one paths.
        if len(sides) == len(set(sides.values())) or selected.isdisjoint(sides):
            continue
        if abs(slab.normal[2]) < 1 - 1e-6:
            continue
        split.add(slab.Uid)
        split.update(g.Uid for g in slab.glazingElement)
        patches.extend(_slab_patches(slab, sides, spaces))
    return split, patches


def _has_3d_geometry(element):
    return getattr(element, 'face', None) is not None and hasattr(element, 'getWeightCenter')


def _slab_patches(slab, sides, spaces, *, active_space_ids=None, height_bounds=None, diagnostics=None):
    """Split each horizontal patch once, first by the rooms below, then above."""
    rooms = {z: _room_region(spaces[z].force_2d()) for z in sides}

    def parts(region, side):
        owners = ((z, region.intersection(rooms[z])) for z in sides if sides[z] == side)
        return partition_adjacency(slab.Uid, region, owners)

    if _has_3d_geometry(slab):
        center = np.asarray(slab.getWeightCenter(), dtype=float).reshape(3)
        normal = np.asarray(slab.normal, dtype=float).reshape(3)
        normal = normal / np.linalg.norm(normal)
        projection = surface_projection(center, normal)
        resolved = resolve_planar_element_geometry(
            slab,
            projection,
            normal,
            center,
            active_owner_ids=set(sides),
            all_active_space_ids=active_space_ids,
        )
        if diagnostics is not None:
            for msg in resolved.diagnostics:
                diagnostics.append(f'{slab.Uid}: {msg}')
        opaque = shapely.force_2d(projection.toWorld(resolved.opaque)) if not resolved.opaque.is_empty else shapely.GeometryCollection()
        openings = []
        for glass in slab.glazingElement:
            if glass.category == 2:  # Air openings have no glazing.
                continue
            ap_uv = resolved.apertures.get(str(glass.Uid), shapely.GeometryCollection())
            if ap_uv.is_empty or ap_uv.area <= 1e-10:
                continue
            openings.append((glass, shapely.force_2d(projection.toWorld(ap_uv))))
    else:
        opaque = _room_region(slab.force_2d())
        openings = []
        if slab.glazingElement:
            outline = shapely.union_all([shapely.Polygon(p.exterior) for p in shapely.get_parts(opaque)])
            for glass in slab.glazingElement:
                opening = outline.intersection(_room_region(glass.force_2d()))
                opaque = opaque.difference(opening)
                if glass.category != 2:  # Air openings have no glazing.
                    openings.append((glass, opening))

    for element, region in [(slab, opaque), *openings]:
        for below, lower in parts(region, 'MoosasCeiling'):
            for above, patch in parts(lower, 'MoosasFloor'):
                # Keep both owners even if only one is simulated. A covered
                # patch must not become exterior when the other room is omitted.
                owners = {z for z in (below, above) if z is not None}
                role = 'MoosasCeiling' if below is not None else 'MoosasFloor'
                if element is not slab:
                    role = 'MoosasSkylight'
                yield dict(face=element, owners=owners, role=role, area=patch.area)


class BalanceModel:
    """Model-driven 5R1C adapter. It does not read RDF or mutate the model."""

    @classmethod
    def from_model(cls, model, network_dict, parameters=None, gain_resolver=None):
        self = cls()
        self.model = model
        self.network_dict = network_dict
        self.parameters = parameters if isinstance(parameters, BalanceParameters) else BalanceParameters(**(parameters or {}))
        spaces = {str(s.id): s for s in model.spaceList}
        if len(spaces) != len(model.spaceList):
            raise ValueError('Model contains duplicate space IDs')
        zones = list(network_dict.get('zones', {}).values())
        mapping = sorted(((int(z['prjIndex']), str(z.get('userName', z.get('id')))) for z in zones))
        if not mapping or len({p for p, _ in mapping}) != len(mapping) or any(n not in spaces for _, n in mapping):
            raise ValueError('Zone prjIndex/userName mapping is incomplete or duplicated')
        self.zone_ids = tuple(n for _, n in mapping)
        self.index = {name: i for i, name in enumerate(self.zone_ids)}
        n = len(mapping)
        self.area = np.array([float(spaces[z].area) for z in self.zone_ids])
        self.volume = np.array([self.area[i] * float(spaces[z].height) for i, z in enumerate(self.zone_ids)])
        self.cm = np.zeros(n)
        self.am = np.zeros(n)
        self.at = np.zeros(n)
        self.hem = np.zeros(n)
        self.hw = np.zeros(n)
        self.solar_area = np.zeros(n)
        self.coupling = np.zeros((n, n))
        # Project each face once per build, without persisting geometry-dependent values.
        areas = {}
        resolved_hosts = {}
        elem_geom = {}
        height_bounds = {}
        self.diagnostics = []

        def gross_area(face):
            if (key := id(face)) not in areas:
                areas[key] = max(0.0, float(face.area))
            return areas[key]

        def opaque_area(face):
            return max(0.0, gross_area(face) - sum(gross_area(g) for g in getattr(face, 'glazingElement', ())))

        def get_elem_geom(face):
            key = id(face)
            if key not in elem_geom:
                n = np.asarray(face.normal, dtype=float).reshape(3)
                n_len = float(np.linalg.norm(n))
                n = n / n_len if n_len > 1e-12 else np.array([0., 0., 1.])
                c = np.asarray(face.getWeightCenter(), dtype=float).reshape(3)
                elem_geom[key] = (c, n)
            return elem_geom[key]

        active_space_ids = set(spaces)
        void_spaces = {str(v.id): v for v in getattr(model, 'voidList', ()) if str(v.id) not in active_space_ids}
        void_uids = set()
        groups_by_zone = {name: space.getAllFaces(to_dict=True) for name, space in spaces.items()}
        host_owners = {}
        for name, groups in groups_by_zone.items():
            for role in ('MoosasWall', 'MoosasFloor', 'MoosasCeiling', 'InternalMass'):
                for face in groups.get(role, ()):
                    uid = str(face.Uid)
                    host_owners.setdefault(uid, set()).add(name)
                    declared = [str(v) for v in getattr(face, 'space', ())]
                    host_owners[uid].update(v for v in declared if v in active_space_ids)
                    if any(v in void_spaces for v in declared):
                        void_uids.add(uid)
        for vspace in void_spaces.values():
            for face in vspace.getAllFaces(to_dict=False):
                void_uids.add(str(face.Uid))

        def resolve_host(face, role, eo):
            key = id(face)
            if key in resolved_hosts:
                return resolved_hosts[key]
            center, normal = get_elem_geom(face)
            projection = surface_projection(center, normal)
            z_bounds_list = [space_elevation_bounds(spaces[oid], height_bounds) for oid in eo if oid in spaces]
            owner_z_bounds = (
                (min(b[0] for b in z_bounds_list), max(b[1] for b in z_bounds_list))
                if z_bounds_list else None
            )
            sibling_shapes = []
            if role == 'MoosasWall' and getattr(face, 'glazingElement', ()):
                from ...transform.geometry.polygon import planar_surface
                seen_sib = {id(face)}
                for oid in eo:
                    for other in groups_by_zone.get(oid, {}).get('MoosasWall', ()):
                        if id(other) in seen_sib or getattr(other, 'category', 0) == 2 or not _has_3d_geometry(other):
                            continue
                        seen_sib.add(id(other))
                        ocenter, onorm = get_elem_geom(other)
                        if abs(float(np.dot(onorm, normal))) <= 0.999:
                            continue
                        if abs(float(np.dot(ocenter - center, normal))) > 0.02:
                            continue
                        ofaces = [f for f in np.asarray(other.face, dtype=object).flatten() if f is not None]
                        if ofaces:
                            sibling_shapes.extend(planar_surface(projection.toUV(f)) for f in ofaces)
            resolved = resolve_planar_element_geometry(
                face,
                projection,
                normal,
                center,
                active_owner_ids=eo,
                all_active_space_ids=active_space_ids,
                owner_z_bounds=owner_z_bounds,
                sibling_wall_shapes=sibling_shapes,
            )
            for msg in resolved.diagnostics:
                note = f'{face.Uid}: {msg}'
                if note not in self.diagnostics:
                    self.diagnostics.append(note)
            data = (projection, center, normal, resolved)
            resolved_hosts[key] = data
            return data

        split, patches = _shared_slabs(spaces, groups_by_zone, self.index.keys())
        # Initialize am with net floor area; wall gross areas are added below.
        self.am[:] = self.area

        surfaces = {}
        handled_3d_hosts = set()
        attached_opening_uids = set()
        partial_3d_items = []
        for name, groups in groups_by_zone.items():
            zone_index = self.index.get(name)
            for role in ('MoosasWall', 'MoosasFloor', 'MoosasCeiling', 'InternalMass'):
                for face in groups.get(role, ()):
                    if face.Uid in split:
                        continue
                    uid = str(face.Uid)
                    is_air_host = getattr(face, 'category', 0) == 2
                    if _has_3d_geometry(face):
                        for g in getattr(face, 'glazingElement', ()):
                            attached_opening_uids.add(str(g.Uid))
                        eo = host_owners[uid]
                        projection, center, normal, resolved = resolve_host(face, role, eo)
                        if uid in handled_3d_hosts:
                            continue
                        handled_3d_hosts.add(uid)
                        footprint = resolved.footprint
                        opaque = resolved.opaque
                        openings = list(getattr(face, 'glazingElement', ()))
                        is_partial = False
                        if role == 'MoosasWall' and (len(eo) > 1 or uid in void_uids):
                            if len(eo) == 1:
                                own_only = owner_extent(spaces[next(iter(eo))], projection, normal, center, footprint, height_bounds=height_bounds)
                                is_partial = footprint.area - own_only.area > 1e-4
                            else:
                                own_map = {
                                    oid: owner_extent(spaces[oid], projection, normal, center, footprint, height_bounds=height_bounds)
                                    for oid in sorted(eo)
                                }
                                is_partial = any(footprint.area - p.area > 1e-4 for p in own_map.values())
                        if is_partial:
                            # Partition partial / void-spanning wall symmetrically per owner.
                            owner_extents = {
                                oid: owner_extent(spaces[oid], projection, normal, center, footprint, height_bounds=height_bounds)
                                for oid in sorted(eo)
                            }
                            emitted_pairs = set()
                            for oid in sorted(eo):
                                own = owner_extents[oid]
                                if own.is_empty or own.area <= 1e-7:
                                    continue
                                if footprint.area - own.area < 1e-5:
                                    own = footprint
                                neighbors = [(o, owner_extents[o]) for o in sorted(eo - {oid}) if not owner_extents[o].is_empty]
                                for other, patch in partition_adjacency(oid, own, neighbors, strip_width=2e-3):
                                    if other is not None:
                                        pair = tuple(sorted((oid, other)))
                                        if pair in emitted_pairs:
                                            continue
                                        emitted_pairs.add(pair)
                                        p_owners = {oid, other}
                                    else:
                                        p_owners = {oid}
                                    p_gross = float(shapely.area(shapely.intersection(footprint, patch)))
                                    p_opaque = float(shapely.area(shapely.intersection(opaque, patch)))
                                    if not is_air_host and p_gross > 1e-7:
                                        for z in p_owners:
                                            if (zi := self.index.get(z)) is not None:
                                                self.am[zi] += p_gross
                                    if not is_air_host and p_opaque > 1e-7:
                                        partial_3d_items.append(dict(face=face, owners=p_owners, role=role, area=p_opaque, exposed=(other is None or uid in void_uids)))
                                    for g in openings:
                                        if getattr(g, 'category', 0) == 2:
                                            continue
                                        ap = resolved.apertures.get(str(g.Uid))
                                        if ap is None or ap.is_empty:
                                            continue
                                        p_ga = float(shapely.area(shapely.intersection(ap, patch)))
                                        if p_ga > 1e-7:
                                            g_role = 'MoosasGlazing'
                                            partial_3d_items.append(dict(face=g, owners=p_owners, role=g_role, area=p_ga, exposed=(other is None or uid in void_uids)))
                        else:
                            # Standard 1-owner or full-contact 1-to-1 shared 3D surface.
                            gross_val = float(footprint.area)
                            opaque_val = float(opaque.area)
                            if not is_air_host:
                                for z in eo:
                                    if (zi := self.index.get(z)) is not None:
                                        if role == 'MoosasWall':
                                            self.am[zi] += gross_val
                                        self._add_mass(zi, face, opaque_val)
                                if role != 'InternalMass' and opaque_val > 1e-7:
                                    partial_3d_items.append(dict(
                                        face=face, owners=set(eo), role=role, area=opaque_val,
                                        pre_added=True, exposed=(uid in void_uids),
                                    ))
                            for g in openings:
                                if getattr(g, 'category', 0) == 2:
                                    continue
                                ap = resolved.apertures.get(str(g.Uid))
                                if ap is None or ap.is_empty:
                                    continue
                                ga = float(ap.area)
                                if ga <= 1e-7:
                                    continue
                                g_role = 'MoosasGlazing' if role == 'MoosasWall' else 'MoosasSkylight'
                                for z in eo:
                                    if (zi := self.index.get(z)) is not None:
                                        self.at[zi] += ga
                                partial_3d_items.append(dict(
                                    face=g, owners=set(eo), role=g_role, area=ga,
                                    pre_added=True, exposed=(uid in void_uids),
                                ))
                    else:
                        # Lightweight mock path (e.g. SimpleNamespace without 3D .face).
                        if zone_index is not None:
                            if role == 'MoosasWall' and not is_air_host:
                                self.am[zone_index] += gross_area(face)
                            if not is_air_host:
                                self._add_mass(zone_index, face, opaque_area(face))
                        if role != 'InternalMass' and not is_air_host:
                            record = surfaces.setdefault(uid, {'face': face, 'owners': set(), 'role': role})
                            record['owners'].add(name)
            for role in ('MoosasGlazing', 'MoosasSkylight'):
                for face in groups.get(role, ()):
                    if face.Uid in split or str(face.Uid) in attached_opening_uids:
                        continue
                    if getattr(face, 'category', 0) == 2:
                        continue
                    if _has_3d_geometry(face) and getattr(face, 'parentFace', None) is not None:
                        continue
                    if zone_index is not None:
                        self.at[zone_index] += gross_area(face)
                    uid = str(face.Uid)
                    record = surfaces.setdefault(uid, {'face': face, 'owners': set(), 'role': role})
                    record['owners'].add(name)

        for item in chain(surfaces.values(), patches, partial_3d_items):
            face, owners = item['face'], item['owners']
            selected = sorted(owners.intersection(self.index))
            if not selected:
                continue
            is_window = item['role'] in ('MoosasGlazing', 'MoosasSkylight') and getattr(face, 'category', 0) != 2
            area = item.get('area')
            if area is None:
                area = gross_area(face) if is_window else opaque_area(face)
            elif not item.get('pre_added'):
                for name in selected:
                    if is_window:
                        self.at[self.index[name]] += area
                    else:
                        self._add_mass(self.index[name], face, area)
            u = max(0.0, float(face.U_Value))
            ua = area * u
            if len(owners) > 1:
                if len(selected) != len(owners):
                    self.diagnostics.append(f"{face.Uid}: shared face spans outside selected airflow zones")
                    continue
                for a, b in combinations(selected, 2):
                    i, j = self.index[a], self.index[b]
                    self.coupling[i, j] += ua
                    self.coupling[j, i] += ua
            else:
                i = self.index[selected[0]]
                if is_window:
                    self.hw[i] += ua
                    self.solar_area[i] += area * max(0.0, float(face.SHGC))
                elif item['role'] != 'MoosasWall' or bool(getattr(face, 'isOuter', False)) or item.get('exposed'):
                    self.hem[i] += ua
        # ISO 13790 5R1C lumps all zone capacitance into C_m (no separate C_air).
        # An all-glazed / air-bounded shaft segment has zero opaque wall/slab
        # mass once category-2 air boundaries are excluded; retain its physical
        # enclosed-air plus glazing-sheet heat capacity instead of failing.
        for i in range(n):
            if self.cm[i] <= 0 and self.at[i] > 0 and self.am[i] > 0 and self.volume[i] > 0:
                air_cm = self.parameters.air_density_kg_m3 * self.parameters.air_specific_heat_j_kgk * self.volume[i]
                glass_cm = 12600.0 * self.at[i]
                self.cm[i] = air_cm + glass_cm
                self.diagnostics.append(
                    f'{self.zone_ids[i]}: all-glazed/air-bounded zone has zero opaque mass; '
                    f'using air+glazing heat capacity {self.cm[i]:.1f} J/K'
                )
        if np.any(self.cm <= 0) or np.any(self.am <= 0) or np.any(self.at <= 0):
            invalid = [self.zone_ids[i] for i in range(n)
                       if self.cm[i] <= 0 or self.am[i] <= 0 or self.at[i] <= 0]
            raise ValueError('5R1C requires positive actual thermal areas and capacities: ' + ', '.join(invalid))
        self.programs = {}
        from ...model.building_templates import space_template, resolve_zone_settings
        for key, zone in network_dict.get('zones', {}).items():
            name = str(zone.get('userName', key))
            settings = resolve_zone_settings(spaces[name], space_template(model, spaces[name]))
            self.programs[name] = {**settings, **zone}
            if not spaces[name].conditioned:
                self.programs[name]['hvac_enabled'] = 0.
        self.gain_resolver = gain_resolver
        self.prj_order = tuple(p for p, _ in mapping)
        return self

    def _add_mass(self, i, face, area):
        self.cm[i] += area * self._element_float(face, 'thickness', 0.2) * self._element_float(
            face, 'volumetric_heat_capacity', 2116000.0)
        self.at[i] += area

    @staticmethod
    def _element_float(element, key, default):
        try:
            value = float(getattr(element, 'settings', {}).get(key, default))
        except (TypeError, ValueError):
            return float(default)
        return value if isfinite(value) and value > 0 else float(default)

    @staticmethod
    def input_signature(model, network, parameters=None):
        """Detect in-place physical/program edits, excluding hourly derived loads."""
        import hashlib
        import json
        fields = ('userName', 'prjIndex', 'volume', 'zone_ppsm',
                  'zone_equipment', 'zone_lighting', 'zone_h_temp', 'zone_c_temp')
        zones = {str(k): {f: z.get(f) for f in fields}
                 for k, z in network.get('zones', {}).items()}
        spaces, surfaces = [], {}
        for space in model.spaceList:
            spaces.append((str(space.id), float(space.area), float(space.height),
                           {f: space.settings.get(f) for f in fields}))
            for role, faces in space.getAllFaces(to_dict=True).items():
                for face in faces:
                    surfaces[(str(space.id), role, str(face.Uid))] = (
                        float(face.area), float(face.U_Value),
                        float(getattr(face, 'SHGC', 0)), bool(getattr(face, 'isOuter', False)),
                        getattr(face, 'settings', {}).get('thickness'),
                        getattr(face, 'settings', {}).get('volumetric_heat_capacity'))
        # Hourly wind pressure is a boundary condition, not a new thermal
        # model. Rebuilding on a weather change would discard all stored heat.
        paths = {uid: {k: v for k, v in path.items() if k != 'pressure'}
                 for uid, path in network.get('paths', {}).items()}
        payload = [spaces, sorted(surfaces.items()), zones, paths,
                   parameters or {}, network.get('thermal', {})]
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()

    def initial_state(self, temperature_c=None):
        value = self.parameters.initial_temperature_c if temperature_c is None else float(temperature_c)
        vals = tuple([value] * len(self.zone_ids))
        return BalanceState(self.zone_ids, vals, vals, vals)

    def gains(self, hoy, internal_w=None, solar_w=None, *, internal=True):
        if internal_w is None:
            internal_w = {}
            for z, i in self.index.items():
                values = {}
                for field in ('zone_ppsm', 'zone_lighting', 'zone_equipment'):
                    values[field] = (0.0 if not internal or self.programs[z].get(field) == 'ALL_ZERO'
                                     else self._program_value(z, field, hoy, 0.0))
                internal_w[z] = self.area[i] * (
                    values['zone_ppsm'] * self.parameters.occupant_sensible_heat_w
                    + values['zone_lighting'] + values['zone_equipment'])
        solar_w = solar_w or {}
        return {z: {'internal_w': float(internal_w.get(z, 0.0)), 'solar_w': float(solar_w.get(z, 0.0))}
                for z in self.zone_ids}

    @staticmethod
    def _zone(cm, am, at, hem, hw, hve, source, g_row, neighbor, tm_prev, tout, gains, solar,
              h_ms_w_m2k, h_is_w_m2k, internal_gain_air_fraction, hvac=0.0):
        hms, his = h_ms_w_m2k * am, h_is_w_m2k * at
        hb = hw + g_row.sum(axis=-1)
        hve = np.maximum(hve, 1e-9)
        h1 = 1 / (1 / hve + 1 / his)
        h2 = h1 + hb
        h3 = 1 / (1 / np.maximum(h2, 1e-9) + 1 / hms)
        boundary = hw * tout + g_row @ neighbor
        phi_ia = internal_gain_air_fraction * gains + hvac
        shared = (1.0 - internal_gain_air_fraction) * gains + solar
        phi_m = am / at * shared
        phi_st = (1 - am / at - hw / (h_ms_w_m2k * at)) * shared
        air_source = (phi_ia + source) / hve
        phi_m_tot = phi_m + hem * tout + h3 * (phi_st + boundary + h1 * air_source) / h2
        tm_next = (tm_prev * (cm / afn.TIME_STEP_SECONDS - 0.5 * (h3 + hem)) + phi_m_tot) / (cm / afn.TIME_STEP_SECONDS + 0.5 * (h3 + hem))
        tm = 0.5 * (tm_next + tm_prev)
        ts = (hms * tm + phi_st + boundary + h1 * air_source) / (hms + hb + h1)
        ta = (his * ts + source + phi_ia) / (his + hve)
        return tm_next, ta, ts

    def _program_value(self, zone, field, hoy, default):
        value = self.programs.get(zone, {}).get(field, default)
        try:
            return float(value)
        except (TypeError, ValueError):
            if self.gain_resolver is None:
                from ...model.building_templates import expand_schedule
                return float(expand_schedule(
                    self.model, value, f'{zone}/{field}', allow_nan=field in {'zone_h_temp','zone_c_temp'})[hoy])
            return float(self.gain_resolver(value, hoy, field, zone))

    def step(self, state, hoy, outdoor_temperature_c, gains, ventilation, ideal_hvac=True):
        if tuple(state.zone_ids) != self.zone_ids:
            raise ValueError('Balance state zone ordering differs')
        if isinstance(ventilation, AirflowThermalBoundary):
            if tuple(ventilation.zone_ids) != self.zone_ids:
                raise ValueError('AFN zone ordering differs from thermal state')
        elif not isinstance(ventilation, VentilationBoundary) or set(ventilation.conductance_w_k) != set(self.zone_ids):
            raise ValueError('R1 boundary zones differ from thermal state')
        p = self.parameters
        if int(hoy) != hoy or not 0 <= int(hoy) <= 8759:
            raise ValueError('hoy must be an integer in [0, 8759]')
        neighbor = np.asarray(state.ta_c, dtype=float)
        conductance = ventilation.conductance_w_k
        if not ideal_hvac and isinstance(ventilation, AirflowThermalBoundary):
            # Same Picard iteration and stopping rule as the scalar HVAC path.
            # Compute all free-running rooms in one call without repeated row sums.
            hve = np.array([conductance[z] for z in self.zone_ids])
            air = ventilation.cp_j_kgk * ventilation.mass_flow_kg_s[:, :-1].T
            outside = air[:, -1] * outdoor_temperature_c
            internal = np.array([float(gains[z].get('internal_w', 0)) for z in self.zone_ids])
            solar = np.array([float(gains[z].get('solar_w', 0)) for z in self.zone_ids])
            previous = np.asarray(state.tm_c, dtype=float)
            for iteration in range(1, p.coupling_max_iterations + 1):
                source = air[:, :-1] @ neighbor + outside
                tm, ta, ts = self._zone(
                    self.cm, self.am, self.at, self.hem, self.hw, hve, source,
                    self.coupling, neighbor, previous, outdoor_temperature_c, internal, solar,
                    p.mass_surface_heat_transfer_w_m2k, p.surface_air_heat_transfer_w_m2k,
                    p.internal_gain_air_fraction)
                if not np.isfinite([tm, ta, ts]).all():
                    raise ValueError('5R1C produced non-finite temperatures')
                if np.max(np.abs(ta - neighbor)) <= p.coupling_tolerance_c:
                    return BalanceState(self.zone_ids, tuple(ta), tuple(ts), tuple(tm)), iteration
                neighbor = 0.5 * (neighbor + ta)
            raise RuntimeError('5R1C inter-zone iteration did not converge')
        for iteration in range(1, p.coupling_max_iterations + 1):
            source = (ventilation.source_w(outdoor_temperature_c, neighbor)
                      if isinstance(ventilation, AirflowThermalBoundary) else ventilation.source_w)
            tm, ta, ts = (np.empty(len(self.zone_ids)) for _ in range(3))
            cooling = set()
            for z, i in self.index.items():
                q = gains[z]
                args = (
                    self.cm[i], self.am[i], self.at[i], self.hem[i], self.hw[i],
                    conductance[z], source[z], self.coupling[i], neighbor,
                    state.tm_c[i], outdoor_temperature_c, float(q.get('internal_w', 0)),
                    float(q.get('solar_w', 0)), p.mass_surface_heat_transfer_w_m2k,
                    p.surface_air_heat_transfer_w_m2k, p.internal_gain_air_fraction)
                tm[i], ta[i], ts[i] = self._zone(*args)
                if ideal_hvac and self._program_value(z, 'hvac_enabled', hoy, 0.) > 0:
                    setpoint = None
                    heat = self._program_value(z, 'zone_h_temp', hoy, float('nan'))
                    cool = self._program_value(z, 'zone_c_temp', hoy, float('nan'))
                    if np.isfinite(heat) and ta[i] < heat:
                        setpoint = heat
                    elif np.isfinite(cool) and ta[i] > cool:
                        setpoint = cool
                    if setpoint is not None:
                        probe = self._zone(*args, 10.0 * self.area[i])
                        if abs(probe[1] - ta[i]) < 1e-12:
                            raise ValueError(f'Degenerate ideal HVAC response in zone {z}')
                        required = 10.0 * self.area[i] * (setpoint - ta[i]) / (probe[1] - ta[i])
                        if required < -1e-6:  # W, ignore round-off at the setpoint
                            cooling.add(z)
                        tm[i], ta[i], ts[i] = self._zone(*args, required)
            if not np.isfinite([tm, ta, ts]).all():
                raise ValueError('5R1C produced non-finite temperatures')
            if np.max(np.abs(ta - neighbor)) <= p.coupling_tolerance_c:
                calls = frozenset(cooling) if ideal_hvac else None
                return BalanceState(self.zone_ids, tuple(ta), tuple(ts), tuple(tm), calls), iteration
            neighbor = 0.5 * neighbor + 0.5 * ta
        raise RuntimeError('5R1C inter-zone iteration did not converge')
