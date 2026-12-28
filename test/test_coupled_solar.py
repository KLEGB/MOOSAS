"""Only visible, front-facing exterior glazing admits direct sky radiation."""
from types import SimpleNamespace

import numpy as np
import pytest

from MoosasPy.simulation.coupling import energy_airflow as ea


def _opening(name, x, zone, normal, outward=None, *, source=-1, kind="glazing"):
    glass = SimpleNamespace(area=2., SHGC=.4, normal=ea.Vector(normal))
    return ea.AfnPath(userName=name, pathType=kind, pathHeight=1., pathWidth=2.,
                      position_x=x, position_z=1., fromZone=source, toZone=zone,
                      orientation=outward, geometry=glass)


def _shade_at_x4(rays, **kwargs):
    return [ray if ray.origin.x == 4 else None for ray in rays]


@pytest.mark.parametrize("trace", [_shade_at_x4, pytest.param(ea.ray_test, marks=pytest.mark.slow)])
def test_direct_sky_gains(monkeypatch, tmp_path, trace):
    front, back, up = [0, 1, 0], [0, -1, 0], [0, 0, 1]
    tilted = _opening("tilted", 16, 5, [0, -3, -4], front)
    paths = [
        _opening("clear", 0, 1, front), _opening("shaded", 4, -1, front, source=2),
        _opening("reversed", 8, 3, back, front), _opening("back", 12, 4, front, back),
        tilted, _opening("skylight", 20, 6, [0, 0, -1], up, kind="skylight"),
        _opening("internal", 24, 2, up, source=1), _opening("leak", 28, 2, up, kind="leakage"),
    ]
    scene = tmp_path / "shade.geo"
    scene.write_text(
        "f,0,window\nfn,0,1,0\nfv,-1,0,0\nfv,-1,0,3\nfv,13,0,3\nfv,13,0,0\n;\n"
        "f,0,shade\nfn,0,1,0\nfv,3,1,0\nfv,3,1,3\nfv,5,1,3\nfv,5,1,0\n;\n", encoding="ascii")
    monkeypatch.setattr(ea, "ray_test", trace)
    network = SimpleNamespace(paths=paths, zones=[], levels=[])
    monkeypatch.setattr(ea, "AfnNetwork", lambda model: network)
    monkeypatch.setattr(ea, "calculate_model_radiation", lambda *args, **kwargs: None)
    monkeypatch.setattr(ea, "write_radiation_geometry", lambda model: str(scene))
    sky = np.zeros((145, 8760))
    sky[0, 0] = sky[-1, 1] = 500.  # Low sun, then zenith.
    coupler = ea.EnergyAirflowCoupler(SimpleNamespace(spaceList=[], voidList=[]), None, sky)
    coupler.networkDict["zones"] = {
        i: dict(prjIndex=i, zone_ppsm=0., zone_equipment=0., zone_lighting=0.) for i in range(1, 7)}

    def gains(hour):
        zones = coupler.updateHeatLoad(hour)["zones"]
        return [zones[i]["zone_transmitted_solar_w"] for i in range(1, 7)]

    clear = 500 * 2 * .4 * coupler.skySeries[0].positions[0].unit().y
    assert clear > 390
    assert gains(0)[:4] == pytest.approx([clear, 0, clear, 0])
    assert gains(1) == pytest.approx([0, 0, 0, 0, 320, 400])
    assert gains(2) == [0.] * 6
    np.testing.assert_array_equal(tilted.geometry.normal.array, [0, -3, -4])
