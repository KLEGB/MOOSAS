from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Polygon

from MoosasPy.model.boundary import MoosasEdge
from MoosasPy.model import MoosasModel
from MoosasPy.simulation.airflow.pressure_model import pressureInput, verified_facade_orientation
from MoosasPy.transform.geometry.element import MoosasWall, MoosasGlazing
from MoosasPy.transform.geometry.geos import Vector


def test_corner_glazing_uses_its_own_plane():
    edge = object.__new__(MoosasEdge)
    edge._MoosasEdge__botBound = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)])
    glazing = SimpleNamespace(
        normal=np.array([0., 1., 0.]),
        getWeightCenter=lambda: [0., 0., 1.5],
    )

    orientation = edge._glazing_orientation(glazing, Vector([-1, 0, 0]))

    np.testing.assert_allclose(orientation.array, [0, -1, 0])


def test_inclined_glazing_is_verified_at_wall_base():
    room = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)])
    glazing = SimpleNamespace(
        Uid="inclined",
        orientation=Vector([-1, 0, -.2]),
        parentFace=SimpleNamespace(normal=np.array([-1., 0., -.2]), level=0),
        getWeightCenter=lambda: [-.3, 2, 1.5],
    )

    orientation = verified_facade_orientation(glazing, room)

    np.testing.assert_allclose(orientation.array, glazing.orientation.array)

    glazing.getWeightCenter = lambda: [-4, 2, 1.5]
    with pytest.raises(ValueError, match="Cannot verify facade for inclined"):
        verified_facade_orientation(glazing, room)


def test_floor_glazing_extends_lintel_plan_trace():
    model = MoosasModel()
    model.levelList = [0., 4.]
    wall = MoosasWall(model, model.includeGeo(Polygon(
        [(0, 0, 0), (2, 0, 0), (2, 0, 3), (5, 0, 3),
         (5, 0, 4), (0, 0, 4)]
    ), cat=0))
    glazing = MoosasGlazing(model, model.includeGeo(Polygon(
        [(2, 0, 0), (5, 0, 0), (5, 0, 3), (2, 0, 3)]
    ), cat=1))
    wall.add_glazing(glazing)
    assert wall.force_2d().length == pytest.approx(5.)


def test_sloped_vertical_panel_keeps_its_plan_trace():
    model = MoosasModel()
    model.levelList = [0., 4.]
    wall = MoosasWall(model, model.includeGeo(Polygon(
        [(0, 0, 0), (5, 0, 2), (5, 0, 4), (0, 0, 3)]
    ), cat=0))
    assert wall.force_2d().length == pytest.approx(5.)


@pytest.mark.parametrize("wind, angle", [
    ([-1., 0., 0.], 0.0),
    ([0., 1., 0.], 0.5),
    ([1., 0., 0.], 1.0),
])
def test_pressure_input_uses_facade_wind_incidence(wind, angle):
    wall = SimpleNamespace(
        face=Polygon([(0, 0, 0), (0, 4, 0), (0, 4, 4), (0, 0, 4)]),
        normal=np.array([-1., 0., 0.]),
    )
    glazing = SimpleNamespace(
        face=Polygon([(0, 1, 1), (0, 3, 1), (0, 3, 3), (0, 1, 3)]),
        normal=wall.normal,
        orientation=Vector(wall.normal),
        parentFace=wall,
    )
    bounds = np.array([[0., 0., 0.], [4., 4., 4.]])

    assert pressureInput(Vector(wind), glazing, model_bounds=bounds)[2] == pytest.approx(angle)
