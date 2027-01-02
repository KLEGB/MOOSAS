"""Regression tests for unified wall-window geometry across Energy, 5R1C, and AFN."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from MoosasPy.model import MoosasModel, configure_model_resources
from MoosasPy.model.boundary import MoosasEdge, MoosasFloor
from MoosasPy.model.building_templates import apply_building_template
from MoosasPy.model.space import MoosasSpace
from MoosasPy.simulation.airflow.balance import BalanceModel
from MoosasPy.simulation.airflow.network import getZoneAndPath
from MoosasPy.simulation.energy.input import build_energy_input
from MoosasPy.transform.geometry.element import MoosasFace, MoosasGlazing, MoosasWall


def _dummy_weather():
    full = lambda v: np.full(8760, float(v), dtype=float)
    location = SimpleNamespace(
        station_id="test", city="Test", state="SH",
        latitude=31.2, longitude=121.3, altitude=3.0, pressure=101325.0,
    )
    return SimpleNamespace(
        location=location,
        temperature=full(20.0),
        humidity_ratio=full(0.008),
        global_radiation=full(0.0),
        diffuse_radiation=full(0.0),
        ground_temperature=full(18.0),
        sky_temperature=full(285.0),
        wind_speed=full(2.0),
        wind_direction=full(180.0),
        pressure=full(101325.0),
    )


def _rect_poly_3d(coords):
    pts = list(coords)
    if pts[0] != pts[-1]:
        pts.append(pts[0])
    return shapely.Polygon(pts)


def _wall_from_polys(model, polys, normal, uid, *, holes=None, category=0):
    geoms = []
    for i, poly in enumerate(polys):
        h = holes[i] if holes is not None else None
        g = model.includeGeo(poly, normal, cat=category, holes=h)
        geoms.append(g)
    wall = MoosasWall(model, geoms)
    wall.Uid = uid
    wall.isOuter = True
    wall.U_Value = 1.0
    wall.settings["thickness"] = 0.2
    wall.settings["volumetric_heat_capacity"] = 2_000_000.0
    return wall


def _glazing_from_poly(model, poly, normal, uid, *, category=1, shgc=0.5, u_val=2.5):
    g = model.includeGeo(poly, normal, cat=category)
    glz = MoosasGlazing(model, g)
    glz.Uid = uid
    glz.isOuter = True
    glz.U_Value = u_val
    glz.SHGC = shgc
    glz.operable = 0.5
    return glz


def _build_box_room(model, room_id, origin_xy=(0.0, 0.0), size_xy=(10.0, 4.0), z0=0.0, z1=3.0, south_wall=None):
    ox, oy = origin_xy
    sx, sy = size_xy
    fp = shapely.box(ox, oy, ox + sx, oy + sy)
    walls = []
    if south_wall is None:
        south_wall = _wall_from_polys(
            model,
            [_rect_poly_3d([(ox, oy, z0), (ox + sx, oy, z0), (ox + sx, oy, z1), (ox, oy, z1)])],
            [0.0, -1.0, 0.0],
            f"{room_id}_S",
        )
    walls.append(south_wall)
    walls.append(_wall_from_polys(
        model,
        [_rect_poly_3d([(ox + sx, oy, z0), (ox + sx, oy + sy, z0), (ox + sx, oy + sy, z1), (ox + sx, oy, z1)])],
        [1.0, 0.0, 0.0],
        f"{room_id}_E",
    ))
    walls.append(_wall_from_polys(
        model,
        [_rect_poly_3d([(ox + sx, oy + sy, z0), (ox, oy + sy, z0), (ox, oy + sy, z1), (ox + sx, oy + sy, z1)])],
        [0.0, 1.0, 0.0],
        f"{room_id}_N",
    ))
    walls.append(_wall_from_polys(
        model,
        [_rect_poly_3d([(ox, oy + sy, z0), (ox, oy, z0), (ox, oy, z1), (ox, oy + sy, z1)])],
        [-1.0, 0.0, 0.0],
        f"{room_id}_W",
    ))
    floors = []
    for elev, nz, fid in ((z0, -1.0, f"{room_id}_floor"), (z1, 1.0, f"{room_id}_ceil")):
        face = MoosasFace(model, model.includeGeo(shapely.force_3d(fp, z=elev), [0.0, 0.0, nz], cat=0))
        face.Uid = fid
        face.isOuter = True
        face.U_Value = 0.5
        face.settings["thickness"] = 0.2
        face.settings["volumetric_heat_capacity"] = 2_000_000.0
        model.faceList.append(face)
        floors.append(MoosasFloor([face]))
    space = MoosasSpace(floors[0], MoosasEdge(walls), floors[1], Uid=room_id)
    for w in walls:
        if room_id not in w.space:
            w.space.append(room_id)
    model.wallList.extend(walls)
    model.spaceList.append(space)
    return space, walls


def _prepare_model(mode):
    """Build identical 10x4x3 m box rooms with 6 m² south window in 4 representations."""
    model = MoosasModel()
    configure_model_resources(model)
    model.levelList = [0.0, 3.0]
    n_s = [0.0, -1.0, 0.0]

    if mode == "gross":
        shell = _rect_poly_3d([(0, 0, 0), (10, 0, 0), (10, 0, 3), (0, 0, 3)])
        south = _wall_from_polys(model, [shell], n_s, "w_south")
        glz = _glazing_from_poly(model, _rect_poly_3d([(2, 0, 0.5), (5, 0, 0.5), (5, 0, 2.5), (2, 0, 2.5)]), n_s, "g_south")
    elif mode == "hole":
        shell = _rect_poly_3d([(0, 0, 0), (10, 0, 0), (10, 0, 3), (0, 0, 3)])
        hole = [np.array([(2, 0, 0.5), (5, 0, 0.5), (5, 0, 2.5), (2, 0, 2.5), (2, 0, 0.5)], dtype=float)]
        south = _wall_from_polys(model, [shell], n_s, "w_south", holes=[hole])
        glz = _glazing_from_poly(model, _rect_poly_3d([(2, 0, 0.5), (5, 0, 0.5), (5, 0, 2.5), (2, 0, 2.5)]), n_s, "g_south")
    elif mode == "multipart_arch":
        # Two hole-free polygons (U-arch + bottom sill strip) enclosing a 6 m² window hole (F28 pattern).
        arch = _rect_poly_3d([
            (0, 0, 0.5), (2, 0, 0.5), (2, 0, 2.5), (5, 0, 2.5), (5, 0, 0.5),
            (10, 0, 0.5), (10, 0, 3), (0, 0, 3),
        ])
        sill = _rect_poly_3d([(0, 0, 0), (10, 0, 0), (10, 0, 0.5), (0, 0, 0.5)])
        south = _wall_from_polys(model, [arch, sill], n_s, "w_south")
        glz = _glazing_from_poly(model, _rect_poly_3d([(2, 0, 0.5), (5, 0, 0.5), (5, 0, 2.5), (2, 0, 2.5)]), n_s, "g_south")
    elif mode == "edge_notch":
        # Bottom-edge cutout matching a floor-reaching 3x2 m window (S01/F18/S05 pattern).
        notched = _rect_poly_3d([
            (0, 0, 0), (2, 0, 0), (2, 0, 2), (5, 0, 2), (5, 0, 0),
            (10, 0, 0), (10, 0, 3), (0, 0, 3),
        ])
        south = _wall_from_polys(model, [notched], n_s, "w_south")
        glz = _glazing_from_poly(model, _rect_poly_3d([(2, 0, 0), (5, 0, 0), (5, 0, 2), (2, 0, 2)]), n_s, "g_south")
    else:
        raise ValueError(mode)

    south.add_glazing(glz)
    glz.space.append("r0")
    model.glazingList.append(glz)
    _build_box_room(model, "r0", south_wall=south)
    apply_building_template(model, "CN/GB55015-2021/3A/Office")
    return model


@pytest.mark.parametrize("mode", ["gross", "hole", "multipart_arch", "edge_notch"])
def test_wall_window_representations_agree_across_energy_and_5r1c(mode):
    model = _prepare_model(mode)
    wx = _dummy_weather()
    en = build_energy_input(model, wx, hours=1)
    zone = en.zones[0]
    south_opaque = [s for s in zone.surfaces if s.source_element_id == "w_south"]
    south_window = [s for s in zone.surfaces if s.source_element_id == "g_south"]

    assert sum(s.area_m2 for s in south_opaque) == pytest.approx(24.0, abs=1e-6)
    assert sum(s.area_m2 for s in south_window) == pytest.approx(6.0, abs=1e-6)
    assert all(s.boundary_condition == "outdoors" for s in south_opaque + south_window)

    bal = BalanceModel.from_model(model, {"zones": {"r0": {"userName": "r0", "prjIndex": 1}}})
    # Gross walls: 30 (south) + 12 (east) + 30 (north) + 12 (west) = 84 m²; floor = 40 m²
    assert bal.am[0] == pytest.approx(84.0 + 40.0, abs=1e-6)
    assert bal.hw[0] == pytest.approx(6.0 * 2.5, abs=1e-6)
    assert bal.solar_area[0] == pytest.approx(6.0 * 0.5, abs=1e-6)
    # Opaque walls: 24 + 12 + 30 + 12 = 78 m² (U=1.0), floor+ceil = 80 m² (U=0.5 -> 40 W/K)
    assert bal.hem[0] == pytest.approx(78.0 * 1.0 + 80.0 * 0.5, abs=1e-6)
    assert bal.at[0] == pytest.approx(78.0 + 6.0 + 80.0, abs=1e-6)
    assert bal.cm[0] == pytest.approx((78.0 + 80.0) * 0.2 * 2_000_000.0, abs=1e-3)


def test_s01_style_half_window_notched_room_has_positive_mass():
    model = MoosasModel()
    configure_model_resources(model)
    model.levelList = [0.0, 3.0]
    n_s = [0.0, -1.0, 0.0]
    lintel = _wall_from_polys(model, [_rect_poly_3d([(0, 0, 1.5), (10, 0, 1.5), (10, 0, 3), (0, 0, 3)])], n_s, "w_s")
    glz = _glazing_from_poly(model, _rect_poly_3d([(0, 0, 0), (10, 0, 0), (10, 0, 1.5), (0, 0, 1.5)]), n_s, "g_s")
    lintel.add_glazing(glz)
    glz.space.append("r0")
    model.glazingList.append(glz)
    _build_box_room(model, "r0", south_wall=lintel)
    apply_building_template(model, "CN/GB55015-2021/3A/Office")

    en = build_energy_input(model, _dummy_weather(), hours=1)
    assert sum(s.area_m2 for s in en.zones[0].surfaces if s.source_element_id == "w_s") == pytest.approx(15.0)
    assert sum(s.area_m2 for s in en.zones[0].surfaces if s.source_element_id == "g_s") == pytest.approx(15.0)

    bal = BalanceModel.from_model(model, {"zones": {"r0": {"userName": "r0", "prjIndex": 1}}})
    assert bal.am[0] == pytest.approx(84.0 + 40.0)
    assert bal.hw[0] == pytest.approx(15.0 * 2.5)
    assert bal.hem[0] == pytest.approx((15.0 + 12.0 + 30.0 + 12.0) + 80.0 * 0.5)


def test_chained_sibling_openings_on_lintel_host():
    """F04 pattern: lintel + curtain glazing with door notch + inset door glazing."""
    model = MoosasModel()
    configure_model_resources(model)
    model.levelList = [0.0, 3.0]
    n_s = [0.0, -1.0, 0.0]
    lintel = _wall_from_polys(model, [_rect_poly_3d([(0, 0, 2.4), (10, 0, 2.4), (10, 0, 3.0), (0, 0, 3.0)])], n_s, "w_lintel")
    curtain_poly = _rect_poly_3d([(0, 0, 0), (3, 0, 0), (3, 0, 2), (6, 0, 2), (6, 0, 0), (10, 0, 0), (10, 0, 2.4), (0, 0, 2.4)])
    door_poly = _rect_poly_3d([(3, 0, 0), (6, 0, 0), (6, 0, 2), (3, 0, 2)])
    g_curtain = _glazing_from_poly(model, curtain_poly, n_s, "g_curtain")
    g_door = _glazing_from_poly(model, door_poly, n_s, "g_door")
    lintel.add_glazing(g_door)     # intentionally reversed order to test fixed-point growth
    lintel.add_glazing(g_curtain)
    g_curtain.space.append("r0")
    g_door.space.append("r0")
    model.glazingList.extend([g_door, g_curtain])
    _build_box_room(model, "r0", south_wall=lintel)
    apply_building_template(model, "CN/GB55015-2021/3A/Office")

    en = build_energy_input(model, _dummy_weather(), hours=1)
    by_id = {s.source_element_id: s.area_m2 for s in en.zones[0].surfaces}
    assert by_id["w_lintel"] == pytest.approx(6.0, abs=1e-6)
    assert by_id["g_curtain"] == pytest.approx(18.0, abs=1e-6)
    assert by_id["g_door"] == pytest.approx(6.0, abs=1e-6)

    bal = BalanceModel.from_model(model, {"zones": {"r0": {"userName": "r0", "prjIndex": 1}}})
    assert bal.am[0] == pytest.approx(84.0 + 40.0, abs=1e-6)
    assert bal.hw[0] == pytest.approx(24.0 * 2.5, abs=1e-6)
    assert bal.hem[0] == pytest.approx((6.0 + 12.0 + 30.0 + 12.0) + 80.0 * 0.5, abs=1e-6)


def test_guards_reject_noncoplanar_detached_and_deduplicate_overlapping_openings():
    model = MoosasModel()
    configure_model_resources(model)
    model.levelList = [0.0, 3.0]
    n_s = [0.0, -1.0, 0.0]
    south = _wall_from_polys(model, [_rect_poly_3d([(0, 0, 0), (10, 0, 0), (10, 0, 3), (0, 0, 3)])], n_s, "w_s")
    g_offset = _glazing_from_poly(model, _rect_poly_3d([(1, -0.3, 0), (3, -0.3, 0), (3, -0.3, 2), (1, -0.3, 2)]), n_s, "g_offset")
    g_detach = _glazing_from_poly(model, _rect_poly_3d([(11, 0, 0), (13, 0, 0), (13, 0, 2), (11, 0, 2)]), n_s, "g_detach")
    g_ov1 = _glazing_from_poly(model, _rect_poly_3d([(4, 0, 0.5), (7, 0, 0.5), (7, 0, 2.5), (4, 0, 2.5)]), n_s, "g_ov1")
    g_ov2 = _glazing_from_poly(model, _rect_poly_3d([(5, 0, 0.5), (8, 0, 0.5), (8, 0, 2.5), (5, 0, 2.5)]), n_s, "g_ov2")
    for g in (g_offset, g_detach, g_ov1, g_ov2):
        south.add_glazing(g)
        g.space.append("r0")
        model.glazingList.append(g)
    _build_box_room(model, "r0", south_wall=south)
    apply_building_template(model, "CN/GB55015-2021/3A/Office")

    en = build_energy_input(model, _dummy_weather(), hours=1)
    by_id = {s.source_element_id: s.area_m2 for s in en.zones[0].surfaces}
    assert "g_offset" not in by_id
    assert "g_detach" not in by_id
    assert by_id["g_ov1"] + by_id["g_ov2"] == pytest.approx(8.0, abs=1e-6)
    assert by_id["w_s"] == pytest.approx(22.0, abs=1e-6)
    assert any("non-coplanar" in n for n in en.warnings)
    assert any("detached" in n for n in en.warnings)
    assert any("overlapping sibling opening" in n for n in en.warnings)


def test_void_courtyard_stays_outdoors_and_void_spanning_wall_is_clipped():
    model = MoosasModel()
    configure_model_resources(model)
    model.levelList = [0.0, 3.0, 6.0]
    n_s = [0.0, -1.0, 0.0]

    # Unsplit 2-storey wall spanning ground-floor open void [0, 3] and 2nd-floor room [3, 6] (S15/S18 pattern).
    w_span = _wall_from_polys(model, [_rect_poly_3d([(0, 0, 0), (10, 0, 0), (10, 0, 6), (0, 0, 6)])], n_s, "w_span")
    w_span.isOuter = False  # stale flag from legacy void neighbor
    g_void = _glazing_from_poly(model, _rect_poly_3d([(2, 0, 1), (5, 0, 1), (5, 0, 2), (2, 0, 2)]), n_s, "g_void")
    g_upper = _glazing_from_poly(model, _rect_poly_3d([(2, 0, 4), (5, 0, 4), (5, 0, 5), (2, 0, 5)]), n_s, "g_upper")
    w_span.add_glazing(g_void)
    w_span.add_glazing(g_upper)
    g_void.space.append("void_0")
    g_upper.space.append("r_upper")
    w_span.space.append("void_0")
    model.glazingList.extend([g_void, g_upper])

    _build_box_room(model, "r_upper", z0=3.0, z1=6.0, south_wall=w_span)
    # Build open void space below r_upper sharing w_span.
    void_space, _ = _build_box_room(model, "void_0", z0=0.0, z1=3.0, south_wall=w_span)
    model.spaceList.remove(void_space)
    model.voidList.append(void_space)
    apply_building_template(model, "CN/GB55015-2021/3A/Office")

    en = build_energy_input(model, _dummy_weather(), hours=1)
    assert len(en.zones) == 1
    surfaces = en.zones[0].surfaces
    w_surfs = [s for s in surfaces if s.source_element_id == "w_span"]
    g_upper_surfs = [s for s in surfaces if s.source_element_id == "g_upper"]
    g_void_surfs = [s for s in surfaces if s.source_element_id == "g_void"]

    assert sum(s.area_m2 for s in w_surfs) == pytest.approx(27.0, abs=1e-4)
    assert all(s.boundary_condition == "outdoors" for s in w_surfs)
    assert sum(s.area_m2 for s in g_upper_surfs) == pytest.approx(3.0, abs=1e-4)
    assert all(s.boundary_condition == "outdoors" for s in g_upper_surfs)
    assert not g_void_surfs

    bal = BalanceModel.from_model(model, {"zones": {"r_upper": {"userName": "r_upper", "prjIndex": 1}}})
    assert bal.hw[0] == pytest.approx(3.0 * 2.5, abs=1e-4)
    assert bal.am[0] == pytest.approx(84.0 + 40.0, abs=1e-4)
    assert bal.hem[0] == pytest.approx((27.0 + 12.0 + 30.0 + 12.0) + 80.0 * 0.5, abs=1e-4)


def test_interstorey_protrusion_clipped_and_category2_air_opening_excluded():
    model = MoosasModel()
    configure_model_resources(model)
    model.levelList = [0.0, 3.0]
    n_s = [0.0, -1.0, 0.0]
    south = _wall_from_polys(model, [_rect_poly_3d([(0, 0, 0), (10, 0, 0), (10, 0, 3), (0, 0, 3)])], n_s, "w_s")
    g_tall = _glazing_from_poly(model, _rect_poly_3d([(1, 0, 0.5), (3, 0, 0.5), (3, 0, 4.5), (1, 0, 4.5)]), n_s, "g_tall")
    g_air = _glazing_from_poly(model, _rect_poly_3d([(6, 0, 0.5), (8, 0, 0.5), (8, 0, 2.5), (6, 0, 2.5)]), n_s, "g_air", category=2)
    south.add_glazing(g_tall)
    south.add_glazing(g_air)
    g_tall.space.append("r0")
    g_air.space.append("r0")
    model.glazingList.extend([g_tall, g_air])
    _build_box_room(model, "r0", south_wall=south)
    apply_building_template(model, "CN/GB55015-2021/3A/Office")

    en = build_energy_input(model, _dummy_weather(), hours=1)
    by_id = {s.source_element_id: s.area_m2 for s in en.zones[0].surfaces}
    assert by_id["g_tall"] == pytest.approx(5.0, abs=1e-2)  # clipped at z=3.0 (2x2.5 m)
    assert "g_air" not in by_id
    assert by_id["w_s"] == pytest.approx(21.0, abs=1e-2)
    assert any("protruding outside owner storey elevation" in n for n in en.warnings)

    bal = BalanceModel.from_model(model, {"zones": {"r0": {"userName": "r0", "prjIndex": 1}}})
    assert bal.hw[0] == pytest.approx(5.0 * 2.5, abs=1e-2)
    assert bal.solar_area[0] == pytest.approx(5.0 * 0.5, abs=1e-2)
    # category-2 air opening excluded from at and hw, leaving opaque 21 + 12 + 30 + 12 + 80 + tall 5 = 160 m²
    assert bal.at[0] == pytest.approx(21.0 + 12.0 + 30.0 + 12.0 + 80.0 + 5.0, abs=1e-2)

    zones, paths = getZoneAndPath(model, calculate_heat=False)
    assert len(zones) == 1
    assert any(str(p.geometry.Uid) == "g_air" for p in paths)


def test_oblique_shared_wall_submillimetre_quantization_preserves_ownership():
    """F17/F22 pattern: 0.35 mm shift between 3D wall and snapped 2D room polygon."""
    model = MoosasModel()
    configure_model_resources(model)
    model.levelList = [0.0, 3.0]
    angle = np.radians(30.0)
    t = np.array([np.cos(angle), np.sin(angle), 0.0])
    n = np.array([np.sin(angle), -np.cos(angle), 0.0])
    p0 = np.array([0.0, 0.0, 0.0])
    p1 = p0 + 6.0 * t
    w_shared = _wall_from_polys(
        model,
        [_rect_poly_3d([tuple(p0), tuple(p1), tuple(p1 + [0, 0, 3]), tuple(p0 + [0, 0, 3])])],
        n,
        "w_shared",
    )
    w_shared.isOuter = False
    g_mid = _glazing_from_poly(
        model,
        _rect_poly_3d([
            tuple(p0 + 1.5 * t + [0, 0, 0.5]),
            tuple(p0 + 4.5 * t + [0, 0, 0.5]),
            tuple(p0 + 4.5 * t + [0, 0, 2.5]),
            tuple(p0 + 1.5 * t + [0, 0, 2.5]),
        ]),
        n,
        "g_mid",
    )
    g_mid.isOuter = False
    w_shared.add_glazing(g_mid)
    g_mid.space.extend(["r0", "r1"])
    w_shared.space.extend(["r0", "r1"])
    model.glazingList.append(g_mid)

    def make_room(rid, side_sign, shift_mm):
        shift = (shift_mm * 1e-3) * n
        q0 = p0[:2] + shift[:2]
        q1 = p1[:2] + shift[:2]
        q2 = q1 + side_sign * 4.0 * n[:2]
        q3 = q0 + side_sign * 4.0 * n[:2]
        poly = shapely.Polygon([q0, q1, q2, q3])
        floors = []
        for elev, nz, fid in ((0.0, -1.0, f"{rid}_f"), (3.0, 1.0, f"{rid}_c")):
            f = MoosasFace(model, model.includeGeo(shapely.force_3d(poly, z=elev), [0, 0, nz], cat=0))
            f.Uid = fid
            f.isOuter = True
            f.U_Value = 0.5
            f.settings["thickness"] = 0.2
            f.settings["volumetric_heat_capacity"] = 2_000_000.0
            model.faceList.append(f)
            floors.append(MoosasFloor([f]))
        edge_walls = [w_shared]
        coords = list(poly.exterior.coords)
        for idx, (a, b) in enumerate(zip(coords[1:-1], coords[2:])):
            wn = _wall_from_polys(
                model,
                [_rect_poly_3d([(a[0], a[1], 0), (b[0], b[1], 0), (b[0], b[1], 3), (a[0], a[1], 3)])],
                [b[1] - a[1], -(b[0] - a[0]), 0.0],
                f"{rid}_w{idx}",
            )
            wn.space.append(rid)
            edge_walls.append(wn)
            model.wallList.append(wn)
        sp = MoosasSpace(floors[0], MoosasEdge(edge_walls), floors[1], Uid=rid)
        model.spaceList.append(sp)

    make_room("r0", -1.0, 0.35)
    make_room("r1", 1.0, 0.0)
    model.wallList.append(w_shared)
    apply_building_template(model, "CN/GB55015-2021/3A/Office")

    en = build_energy_input(model, _dummy_weather(), hours=1)
    for z in en.zones:
        w_area = sum(s.area_m2 for s in z.surfaces if s.source_element_id == "w_shared")
        g_area = sum(s.area_m2 for s in z.surfaces if s.source_element_id == "g_mid")
        assert w_area == pytest.approx(12.0, abs=1e-3)
        assert g_area == pytest.approx(6.0, abs=1e-3)
        assert all(s.boundary_condition == "adiabatic" for s in z.surfaces if s.source_element_id in {"w_shared", "g_mid"})


def test_all_glazed_air_bounded_shaft_zone_initializes_and_steps_in_5r1c():
    """S19 pattern: curtain-glass walls + category-2 air walls/slabs -> positive air+glass cm."""
    from MoosasPy.simulation.airflow.balance import VentilationBoundary

    model = MoosasModel()
    configure_model_resources(model)
    model.levelList = [0.0, 3.0]
    w_s = _wall_from_polys(model, [_rect_poly_3d([(0, 0, 0), (2, 0, 0), (2, 0, 3), (0, 0, 3)])], [0, -1, 0], "w_s")
    g_s = _glazing_from_poly(model, _rect_poly_3d([(0, 0, 0), (2, 0, 0), (2, 0, 3), (0, 0, 3)]), [0, -1, 0], "g_s")
    w_s.add_glazing(g_s)
    g_s.space.append("shaft")
    model.glazingList.append(g_s)

    w_e = _wall_from_polys(model, [_rect_poly_3d([(2, 0, 0), (2, 1, 0), (2, 1, 3), (2, 0, 3)])], [1, 0, 0], "w_e", category=2)
    w_n = _wall_from_polys(model, [_rect_poly_3d([(2, 1, 0), (0, 1, 0), (0, 1, 3), (2, 1, 3)])], [0, 1, 0], "w_n")
    g_n = _glazing_from_poly(model, _rect_poly_3d([(2, 1, 0), (0, 1, 0), (0, 1, 3), (2, 1, 3)]), [0, 1, 0], "g_n")
    w_n.add_glazing(g_n)
    g_n.space.append("shaft")
    model.glazingList.append(g_n)
    w_w = _wall_from_polys(model, [_rect_poly_3d([(0, 1, 0), (0, 0, 0), (0, 0, 3), (0, 1, 3)])], [-1, 0, 0], "w_w", category=2)

    fp = shapely.box(0, 0, 2, 1)
    floors = []
    for elev, nz, fid in ((0.0, -1.0, "fl"), (3.0, 1.0, "cl")):
        f = MoosasFace(model, model.includeGeo(shapely.force_3d(fp, z=elev), [0, 0, nz], cat=2))
        f.Uid = fid
        model.faceList.append(f)
        floors.append(MoosasFloor([f]))

    sp = MoosasSpace(floors[0], MoosasEdge([w_s, w_e, w_n, w_w]), floors[1], Uid="shaft")
    for w in (w_s, w_e, w_n, w_w):
        w.space.append("shaft")
    model.wallList.extend([w_s, w_e, w_n, w_w])
    model.spaceList.append(sp)
    apply_building_template(model, "CN/GB55015-2021/3A/Office")

    bal = BalanceModel.from_model(model, {"zones": {"shaft": {"userName": "shaft", "prjIndex": 1}}})
    expected_cm = 1.2 * 1000.0 * 6.0 + 12600.0 * 12.0
    assert bal.cm[0] == pytest.approx(expected_cm, rel=1e-6)
    assert bal.at[0] == pytest.approx(12.0, abs=1e-6)
    assert any("zero opaque mass" in d for d in bal.diagnostics)
    state, _ = bal.step(bal.initial_state(22.0), 0, 25.0, bal.gains(0, internal_w={"shaft": 50.0}),
                        VentilationBoundary.zero(bal.zone_ids), ideal_hvac=False)
    assert np.isfinite(state.ta_c[0]) and state.ta_c[0] > 22.0


def test_dropped_soffit_ceiling_keeps_full_storey_window_and_curb_skylight():
    """F14 dropped ceiling (offset=-1.5) and S22 curb skylight (offset=1.0 m) preserve full area."""
    from MoosasPy.transform.geometry.element import MoosasSkylight

    model = MoosasModel()
    configure_model_resources(model)
    model.levelList = [0.0, 4.5]
    n_s = [0.0, -1.0, 0.0]
    south = _wall_from_polys(model, [_rect_poly_3d([(0, 0, 0), (10, 0, 0), (10, 0, 4.5), (0, 0, 4.5)])], n_s, "w_s")
    glz = _glazing_from_poly(model, _rect_poly_3d([(1, 0, 0), (5, 0, 0), (5, 0, 4.5), (1, 0, 4.5)]), n_s, "g_s")
    south.add_glazing(glz)
    glz.space.append("r0")
    model.glazingList.append(glz)

    fp = shapely.box(0, 0, 10, 4)
    floor_face = MoosasFace(model, model.includeGeo(shapely.force_3d(fp, z=0.0), [0, 0, -1], cat=0))
    floor_face.Uid = "fl"
    ceil_face = MoosasFace(model, model.includeGeo(shapely.force_3d(fp, z=3.0), [0, 0, 1], cat=0))
    ceil_face.Uid = "cl"
    ceil_face.level = 4.5
    ceil_face.offset = -1.5  # dropped soffit inside a 4.5 m storey
    sky = MoosasSkylight(model, model.includeGeo(shapely.force_3d(shapely.box(2, 1, 4, 3), z=4.0), [0, 0, 1], cat=1))
    sky.Uid = "sky_curb"
    sky.isOuter = True
    sky.U_Value = 2.5
    sky.SHGC = 0.5
    sky.space.append("r0")
    ceil_face.add_glazing(sky)
    model.skylightList.append(sky)
    model.faceList.extend([floor_face, ceil_face])

    walls = [south]
    for pts, nrm, uid in (
        ([(10, 0, 0), (10, 4, 0), (10, 4, 4.5), (10, 0, 4.5)], [1, 0, 0], "w_e"),
        ([(10, 4, 0), (0, 4, 0), (0, 4, 4.5), (10, 4, 4.5)], [0, 1, 0], "w_n"),
        ([(0, 4, 0), (0, 0, 0), (0, 0, 4.5), (0, 4, 4.5)], [-1, 0, 0], "w_w"),
    ):
        walls.append(_wall_from_polys(model, [_rect_poly_3d(pts)], nrm, uid))
    sp = MoosasSpace(MoosasFloor([floor_face]), MoosasEdge(walls), MoosasFloor([ceil_face]), Uid="r0")
    for w in walls:
        w.space.append("r0")
    model.wallList.extend(walls)
    model.spaceList.append(sp)
    apply_building_template(model, "CN/GB55015-2021/3A/Office")

    en = build_energy_input(model, _dummy_weather(), hours=1)
    by_id = {s.source_element_id: s.area_m2 for s in en.zones[0].surfaces}
    assert by_id["g_s"] == pytest.approx(18.0, abs=1e-6)
    assert by_id["sky_curb"] == pytest.approx(4.0, abs=1e-6)
