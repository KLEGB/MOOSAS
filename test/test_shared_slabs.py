"""5R1C must account for each room's share of a continuous horizontal slab."""
from types import SimpleNamespace

import pytest
from numpy.testing import assert_allclose
from shapely import box

from MoosasPy.model.building_templates import apply_building_template
from MoosasPy.simulation.airflow.balance import BalanceModel, VentilationBoundary


class _Slab(SimpleNamespace):
    reads = 0

    @property
    def area(self):
        self.reads += 1
        return self.force_2d().area


def _balance(below, above=(), *, opening=None, selected=None):
    # Room intervals along a 10 m by 1 m slab, U = 2 W/(m² K), C = 360 kJ/(m² K).
    slab = _Slab(Uid="slab", U_Value=2., normal=(0, 0, 1),
                 settings=dict(thickness=.2, volumetric_heat_capacity=1.8e6),
                 force_2d=lambda: box(0, 0, 10, 1), glazingElement=[])
    if opening is not None:
        slab.glazingElement.append(SimpleNamespace(
            Uid="opening", U_Value=3., area=2., category=opening, SHGC=.5, force_2d=lambda: box(1, 0, 3, 1)))
    rooms = []
    for role, intervals in (("MoosasCeiling", below), ("MoosasFloor", above)):
        for left, right in intervals:
            groups = {role: [slab], "MoosasSkylight": slab.glazingElement}
            rooms.append(SimpleNamespace(
                id=str(len(rooms)), area=right - left, height=3., conditioned=True,
                settings={}, explicit_settings=[], getAllFaces=lambda to_dict, g=groups: g,
                force_2d=lambda a=left, b=right: box(a, 0, b, 1)))
    model = SimpleNamespace(spaceList=rooms, buildingTemplate={})
    apply_building_template(model, "CN/GB55015-2021/3A/Office")
    zones = {s.id: dict(userName=s.id, prjIndex=i + 1) for i, s in enumerate(rooms[:selected])}
    return BalanceModel.from_model(model, {"zones": zones})


def test_shared_roof_converges_without_heating_other_rooms():
    b = _balance([(0, 1), (1, 2), (2, 3), (3, 4), (4, 10)])
    gains = b.gains(0, internal_w={"0": 10.})
    state, _ = b.step(b.initial_state(20.), 0, 20., gains,
                      VentilationBoundary.zero(b.zone_ids), ideal_hvac=False)
    assert state.ta_c[0] > 20.
    assert_allclose(state.ta_c[1:], 20., atol=1e-6)


@pytest.mark.parametrize("below, above", [([(0, 2), (2, 10)], []), ([], [(0, 2), (2, 10)])])
def test_one_sided_slab_splits_area_and_capacity(below, above):
    b = _balance(below, above)
    assert_allclose(b.coupling, 0)
    assert_allclose(b.hem, [4, 16])
    assert_allclose(b.at, [2, 8])
    assert_allclose(b.cm, [720000, 2880000])


def test_slab_conducts_across_overlaps_and_exposes_both_ends():
    b = _balance([(0, 4), (4, 8)], [(1, 3), (3, 10)])
    assert_allclose(b.coupling, [[0, 0, 4, 2], [0, 0, 0, 8], [4, 0, 0, 0], [2, 8, 0, 0]])
    assert_allclose(b.hem, [2, 0, 0, 4])
    assert_allclose(b.at, [4, 4, 2, 7])


def test_omitted_room_still_masks_the_exterior():
    b = _balance([(0, 4), (4, 8)], [(1, 3), (3, 10)], selected=3)
    assert_allclose(b.coupling, [[0, 0, 4], [0, 0, 0], [4, 0, 0]])
    assert_allclose(b.hem, [2, 0, 0])


@pytest.mark.parametrize("category, hw, solar, area", [(1, 3, .5, [2, 8]), (2, 0, 0, [1, 7])])
def test_skylight_or_air_opening_across_two_rooms(category, hw, solar, area):
    b = _balance([(0, 2), (2, 10)], opening=category)
    assert_allclose(b.hem, [2, 14])
    assert_allclose(b.hw, hw)
    assert_allclose(b.solar_area, solar)
    assert_allclose(b.at, area)
    assert_allclose(b.cm, [360000, 2520000])


def test_overlapping_rooms_on_one_side_cannot_claim_the_same_area_twice():
    with pytest.raises(ValueError, match="overlapping boundary owners"):
        _balance([(0, 6), (5, 10)])


def test_one_to_one_slab_keeps_full_contact():
    b = _balance([(0, 10)], [(0, 10)])
    assert_allclose(b.coupling, [[0, 20], [20, 0]])
    assert_allclose(b.hem, 0)
    assert_allclose(b.cm, [3600000, 3600000])


def test_face_area_is_reused_only_within_one_build():
    b = _balance([(0, 10)], [(0, 10)])
    slab = b.model.spaceList[0].getAllFaces(to_dict=True)["MoosasCeiling"][0]
    assert slab.reads == 1
    slab.force_2d = lambda: box(0, 0, 8, 1)
    rebuilt = BalanceModel.from_model(b.model, b.network_dict)
    assert slab.reads == 2
    assert rebuilt.coupling[0, 1] == 16
