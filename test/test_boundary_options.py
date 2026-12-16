from __future__ import annotations

import pytest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from MoosasPy.model import MoosasModel
from MoosasPy.transform import TransformOptions, transform
from MoosasPy.transform.stages.boundary import prepare_boundary_geometry
from MoosasPy.transform.geometry.element import MoosasGeometry, MoosasWall
from MoosasPy.transform.stages.classification import (
    classify_horizontal_surfaces, classify_predefined_walls, classify_vertical_surfaces,
)
from MoosasPy.transform.stages.validation import validate_model
from MoosasPy.utils import np, shapely


def _three_story_box() -> MoosasModel:
    model = MoosasModel()
    faces = []
    for index, z_value in enumerate((0.0, 3.0, 6.0, 9.0)):
        faces.append(
            MoosasGeometry(
                np.array([
                    [0.0, 0.0, z_value],
                    [10.0, 0.0, z_value],
                    [10.0, 8.0, z_value],
                    [0.0, 8.0, z_value],
                ]),
                f'level_{index}',
                np.array([0.0, 0.0, 1.0]),
            )
        )
    walls = (
        ([[0, 0, 0], [0, 0, 9], [10, 0, 9], [10, 0, 0]], [0, -1, 0]),
        ([[10, 0, 0], [10, 0, 9], [10, 8, 9], [10, 8, 0]], [1, 0, 0]),
        ([[10, 8, 0], [10, 8, 9], [0, 8, 9], [0, 8, 0]], [0, 1, 0]),
        ([[0, 8, 0], [0, 8, 9], [0, 0, 9], [0, 0, 0]], [-1, 0, 0]),
    )
    for index, (face, normal) in enumerate(walls):
        faces.append(MoosasGeometry(np.asarray(face), f'wall_{index}', np.asarray(normal)))
    model.geometryList = faces
    model.geoId = [geometry.faceId for geometry in faces]
    model.newIndex = len(faces)
    return model


def test_boundary_options_default_to_disabled():
    options = TransformOptions()
    assert options.zoning_mode == "real"
    with pytest.raises(ValueError, match="Invalid zoning_mode"):
        TransformOptions(zoning_mode="invalid")


def test_air_boundary_projection_creates_only_a_wall():
    model = MoosasModel()
    model.levelList = [0.0, 3.0]

    wall = MoosasWall.fromProjection(
        shapely.linestrings([[0.0, 0.0], [5.0, 0.0]]),
        bottom=0.0,
        top=3.0,
        model=model,
        airBoundary=True,
    )

    assert wall.is_air_boundary
    assert wall.glazingElement == []
    assert len(model.glazingList) == 0


def test_air_boundary_without_model_spaces_is_valid():
    model = MoosasModel()
    model.levelList = [0.0, 3.0]
    wall = MoosasWall.fromProjection(
        shapely.linestrings([[0.0, 0.0], [5.0, 0.0]]),
        bottom=0.0,
        top=3.0,
        model=model,
        airBoundary=True,
    )
    model.wallList = [wall]

    assert validate_model(model) is model

    wall.space = ["missing-space"]
    with pytest.raises(ValueError, match="references an unknown model space"):
        validate_model(model)


def test_category_two_vertical_geometry_is_classified_as_air_boundary_wall():
    model = _three_story_box()
    for geometry in model.geometryList[:4]:
        geometry.setCategory(4)
    air_geometry = MoosasGeometry(
        np.array([
            [2.0, 0.0, 0.0],
            [2.0, 0.0, 3.0],
            [2.0, 8.0, 3.0],
            [2.0, 8.0, 0.0],
        ]),
        "air_boundary",
        np.array([1.0, 0.0, 0.0]),
        2,
    )
    model.geometryList.append(air_geometry)
    model.geoId.append(air_geometry.faceId)

    model, ids, walls, _ = classify_horizontal_surfaces(model)
    model = classify_predefined_walls(model, walls)
    classified = classify_vertical_surfaces(model, ids)
    air_walls = [wall for wall in classified.wallList if wall.is_air_boundary]

    assert len(air_walls) == 1
    assert air_walls[0].glazingElement == []
    assert all(glazing.category != 2 for glazing in classified.glazingList)


def test_disabled_boundary_operations_preserve_geometry_objects():
    case = Path(__file__).parent / "caseFile" / "test90_restockwithattic.geo"
    with patch("MoosasPy.transform.pipeline.prepare_boundary_geometry") as simplify:
        model = transform(str(case), stdout=StringIO())
    assert model.spaceList
    simplify.assert_not_called()


def test_simplify_boundary_builds_one_obb_per_story():
    model = prepare_boundary_geometry(_three_story_box())

    assert len(model.geometryList) == 18
    assert {
        geometry.faceId.split('_')[0]
        for geometry in model.geometryList
        if geometry.faceId.startswith('layer')
    } == {'layer1', 'layer2', 'layer3'}


def test_simplify_boundary_rejects_single_level_geometry():
    model = _three_story_box()
    model.geometryList = model.geometryList[:1]

    with pytest.raises(ValueError, match='at least two horizontal levels'):
        prepare_boundary_geometry(model)


def test_simplify_boundary_scales_obb_to_original_plan_area_preserving_aspect_ratio():
    model = MoosasModel()
    l_footprint = np.array([
        [0.0, 0.0], [10.0, 0.0], [10.0, 5.0],
        [5.0, 5.0], [5.0, 10.0], [0.0, 10.0],
    ])
    faces = [
        MoosasGeometry(
            np.column_stack((l_footprint, np.full(len(l_footprint), z_value))),
            f'level_{idx}',
            np.array([0.0, 0.0, 1.0]),
        )
        for idx, z_value in enumerate((0.0, 3.0))
    ]
    for idx, (a, b) in enumerate(zip(l_footprint, np.roll(l_footprint, -1, axis=0))):
        edge = b - a
        normal = np.array([edge[1], -edge[0], 0.0]) / np.linalg.norm(edge)
        quad = np.array([[a[0], a[1], 0.0], [a[0], a[1], 3.0], [b[0], b[1], 3.0], [b[0], b[1], 0.0]])
        faces.append(MoosasGeometry(quad, f'wall_{idx}', normal))
    model.geometryList = faces
    model.geoId = [g.faceId for g in faces]
    model.newIndex = len(faces)

    from MoosasPy.transform.geometry.geos import Vector

    simplified = prepare_boundary_geometry(model)
    floors = [
        shapely.Polygon(shapely.get_coordinates(g.face)[:, :2])
        for g in simplified.geometryList
        if abs(float(Vector(g.normal).array[2])) > 0.7
    ]
    assert len(floors) == 2
    for floor in floors:
        assert floor.area == pytest.approx(75.0, abs=0.05)
        coords = np.asarray(floor.exterior.coords)[:-1]
        side_lengths = sorted(np.linalg.norm(np.diff(np.vstack([coords, coords[0]]), axis=0), axis=1))
        assert side_lengths[-1] / side_lengths[0] == pytest.approx(1.0, abs=1e-3)
