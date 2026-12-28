"""Run a one-room 5R1C solve with fixed reference energy and airflow inputs."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from MoosasPy.simulation.airflow.balance import BalanceModel, BalanceParameters
from MoosasPy.simulation.airflow.runner import AirflowResult, AirflowZoneResult
from MoosasPy.simulation.coupling import energy_airflow as ea


def _run_room(tmp_path, enabled, *, ideal=True, reference=26., outdoor=33., flows=None):
    n = len(enabled)
    zone = dict(userName="A", zone_name="Office", prjIndex=1, zone_area=40., zone_ppsm=.1,
                zone_equipment=12.5, zone_lighting=0., zone_c_temp=26., zone_h_temp=18.,
                hvac_enabled=enabled + [0.] * (8760 - n))
    thermal = dict(backend="5r1c", ideal_hvac=ideal, initial_temperature_c=30., relaxation=1.)
    paths = SimpleNamespace(workspace=str(tmp_path), path=str(tmp_path))
    coupler = object.__new__(ea.EnergyAirflowCoupler)
    coupler.model, coupler.paths, coupler._gain_cache = SimpleNamespace(spaceList=[]), [], {}
    coupler.networkDict = dict(zones={"A": zone}, paths={}, thermal=thermal)
    coupler.weather = SimpleNamespace(temperature=np.full(8760, outdoor))
    coupler.runtime = {"vent_paths": paths}

    room = BalanceModel()
    room.zone_ids, room.index, room.parameters = ("A",), {"A": 0}, BalanceParameters()
    room.programs, room.gain_resolver = {"A": zone}, coupler._resolve_gain_value
    room.area, room.volume, room.cm = np.array([[40.], [120.], [6.6e6]])
    room.am, room.at, room.hem, room.hw = np.array([[100.], [180.], [70.], [40.]])
    room.coupling = np.zeros((1, 1))

    energy = dict(start_hour=0, temperature_hourly=[reference] * n, volume_m3=120.,
                  cooling_cop=3., cooling_hourly=[.025] * n)
    air = AirflowZoneResult("A", "z001", 0., 120., (), ())
    with (patch.object(type(coupler), "energyTask", return_value={"A": energy}),
          patch.object(type(coupler), "buildBalanceModel", return_value=room),
          patch.object(type(coupler), "_ensure_runtime_workspace"),
          patch.object(ea.VentPaths, "create", return_value=paths),
          patch.object(ea, "_write_project_temperatures"),
          patch.object(ea, "AirflowRunner") as runner):
        runner.return_value.run.side_effect = [
            AirflowResult(zones=(air,), workspace=paths, mass_flow_matrix_kg_s=np.array([[0, m], [m, 0]]))
            for m in (flows or [.04] * (2 * n))]
        return coupler.coupledTask(start_hoy=0, end_hoy=n - 1, iteration=2,
                                   preheat=0, mode="ping-pong", sigma=0.)["Office"]


@pytest.mark.parametrize("reference", [26., 40.])
def test_start_at_setpoint_with_and_without_extra_load(tmp_path, reference):
    result = _run_room(tmp_path, [0, 1, 1], reference=reference)
    hot, *controlled = result["Temperature"]
    assert 30 < hot < 40
    assert controlled == pytest.approx([26., 26.])
    assert result["Comfort"][1:] == [1, 1]
    assert result["startup_cooling_event"] == [False, True, False]
    extra = 1.205 * 1006 * 120 * max(0., hot - reference) / (3.6e6 * 40 * 3)
    assert result["startup_cooling_load"] == pytest.approx([0., extra, 0.])
    assert result["total_energy_vent"] == pytest.approx([0., .025 + extra, .025])


@pytest.mark.parametrize("ideal", [True, False])
def test_first_sample_is_not_a_start_and_restart_counts_once(tmp_path, ideal):
    result = _run_room(tmp_path, [1, 1, 0, 1], ideal=ideal)
    assert result["startup_cooling_event"] == [False, False, False, True]
    assert result["startup_cooling_load"][-1] > 0


@pytest.mark.parametrize("outdoor, flow, middle_load", [(33., .08, .025), (14., .25, 0.)])
def test_tail_averaging_does_not_create_a_restart(tmp_path, outdoor, flow, middle_load):
    # Only hour two misses flow tolerance. Both trials cool at 33 °C, only one at 14 °C.
    result = _run_room(tmp_path, [1, 1, 1], outdoor=outdoor, flows=[.04, .04, .04, flow, .04, .04])
    assert result["Temperature"][::2] == pytest.approx([26., 26.])
    assert result["startup_cooling_event"] == [False] * 3
    assert result["total_base_load"] == pytest.approx([.025, middle_load, .025])
