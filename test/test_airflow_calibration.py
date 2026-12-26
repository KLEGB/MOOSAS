"""Calibration and geometry during airflow path rebuilds and PRJ export."""
import json
from types import SimpleNamespace

import pytest

from MoosasPy.simulation.airflow import network as afn


def _path(kind, width=1., index=1, **kwargs):
    return afn.AfnPath(userName=kind, prjIndex=index, fromZone=-1, toZone=1, pathType=kind,
                       winType=int(kind == "glazing"), pathHeight=2., pathWidth=width, **kwargs)


@pytest.mark.parametrize("source", ["partial", "generated"])
@pytest.mark.parametrize("kind, calibration", [
    ("glazing", {"cd": .6599}),
    ("skylight", {"coef": .51}),
    ("leakage", {"area3": .00008, "expt": .65704, "coef": .95, "pres": 5.}),
])
def test_calibration_survives_json_and_resize(kind, calibration, source):
    data = _path(kind, operable=.5).toDict()
    if source == "partial":
        data["element"] = {"operable": .5}
    data["element"].update(calibration)
    path = afn.AfnPath(**json.loads(json.dumps(data)))
    path.pathWidth = 3.
    resized = _path(kind, width=3., operable=.5)
    assert path.toDict()["element"] == (resized.element | calibration)


def test_manual_flow_coefficients_survive_export():
    manual = dict(dtype="plr_leak3", lam=.0123, turb=.0456, expt=.77, area3=.003)
    data = _path("leakage", element=manual).toDict()
    assert manual.items() <= afn.AfnPath(**data).toDict()["element"].items()


def test_changing_type_resets_generated_defaults():
    path = _path("leakage")
    path.pathType = "skylight"
    assert _path("skylight").element.items() <= path.toDict()["element"].items()


def test_space_leak_uses_path_defaults(monkeypatch):
    monkeypatch.setattr(afn, "_space_exterior_facade_width", lambda space: 1.)
    space = SimpleNamespace(height=2., getWeightCenter=lambda: (0, 0, 1))
    leak = afn._build_leakage_path_from_space(space, afn.AfnZone(userName="A", prjIndex=1))
    defaults = _path("leakage").element
    for key in ("expt", "area3", "pres", "coef"):
        assert leak.element[key] == defaults[key]


@pytest.mark.slow
def test_prj_preserves_calibration_and_scales_once(tmp_path):
    window, leak = _path("glazing", operable=.5), _path("leakage", index=2)
    window.element["cd"] = .6599
    leak.element.update(expt=.65704, area3=.00008, coef=.95, pres=5.)
    room = afn.AfnZone(userName="room", prjIndex=1, volume=30., boundary="0 0 4 0 4 3 0 3")
    prj = tmp_path / "room.prj"
    network = afn.buildNetworkFile(pathList=[window, leak], zoneList=[room],
                                   networkFilePath=str(tmp_path / "room.json"))
    afn.buildPrj(networkFilePath=network, prjFilePath=str(prj))
    rows = prj.read_text().splitlines()

    def fields(kind):
        i = next(i for i, line in enumerate(rows) if kind in line.split())
        return list(map(float, rows[i + 2].split()))

    assert fields("dor_pl2")[4:7] == pytest.approx([1., .5, .6599])
    assert fields("plr_leak3")[2:8] == pytest.approx([.65704, .95, 5., 0., 0., 2 * .00008])
