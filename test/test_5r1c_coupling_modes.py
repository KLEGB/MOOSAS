"""Mode/state contracts without native CONTAM binaries or an external RDF."""
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile

import numpy as np
import pytest

from MoosasPy.simulation.airflow.balance import BalanceParameters, BalanceState, BalanceModel
from MoosasPy.simulation.airflow.runner import AirflowResult, AirflowZoneResult
from MoosasPy.simulation.workspace import WorkspaceReport

module = importlib.import_module('MoosasPy.simulation.coupling.energy_airflow')
Coupler = module.EnergyAirflowCoupler


@pytest.fixture
def rig(monkeypatch, tmp_path):
    records = SimpleNamespace(native=[], steps=[], builds=0, writer_fail=False, native_fail=False)
    def paths(work_dir=None):
        folder = Path(tempfile.mkdtemp(dir=work_dir or tmp_path))
        (folder / 'project').mkdir()
        return SimpleNamespace(workspace=str(folder))
    monkeypatch.setattr(module.VentPaths, 'create', staticmethod(paths))
    class Thermal:
        zone_ids = ('room',)
        index = {'room': 0}
        volume = np.array([30.0])
        parameters = BalanceParameters()
        def initial_state(self, value=None):
            value = 20.0 if value is None else float(value)
            return BalanceState(self.zone_ids, (value,), (value,), (value,))
        def gains(self, hoy, **kwargs):
            return {'room': {'internal_w': float(hoy + 1), 'solar_w': 0.0}}
        def step(self, state, hoy, tout, gains, boundary, **kwargs):
            records.steps.append((hoy, state, boundary.mass_flow_kg_s.copy()))
            # Use actual directional boundary source, so fixed kg/s does not
            # freeze the outdoor/interzone thermal source.
            rise = .1 + .001 * boundary.source_w(tout, state.ta_c)['room'] + .01 * gains['room']['internal_w']
            values = [(getattr(state, f)[0] + rise,) for f in ('ta_c', 'ts_c', 'tm_c')]
            return BalanceState(self.zone_ids, *values), 2
    def build(self, **kwargs):
        records.builds += 1
        return Thermal()
    monkeypatch.setattr(Coupler, 'buildBalanceModel', build)
    monkeypatch.setattr(BalanceModel, 'input_signature', staticmethod(
        lambda model, network, parameters: (model.version, json.dumps(network, sort_keys=True))))
    class Native:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
        def run(self):
            if records.native_fail:
                raise RuntimeError('native failure')
            records.native.append(self.kwargs)
            root = Path(self.kwargs['paths'].workspace)
            (root / 'project' / 'model.prj').write_text('reference project')
            zone = AirflowZoneResult('room', 'z001', 0., 30., (20.,), (1.,))
            return AirflowResult(workspace=WorkspaceReport(str(root), True), zones=(zone,),
                                 warnings=(), mass_flow_matrix_kg_s=np.array([[0., .1], [.1, 0.]]))
    monkeypatch.setattr(module, 'AirflowRunner', Native)
    def write(temperatures, project):
        if records.writer_fail:
            raise OSError('write failure')
        Path(project).write_text(repr(temperatures.tolist()))
    monkeypatch.setattr(module, '_write_project_temperatures', write)
    def ensure(self, reset=False):
        if reset or 'vent_paths' not in self.runtime:
            self.runtime['vent_paths'] = paths()
    monkeypatch.setattr(Coupler, '_ensure_runtime_workspace', ensure)
    monkeypatch.setattr(Coupler, 'updateHeatLoad', lambda self, hoy, energyDict=None: self.networkDict)
    monkeypatch.setattr(Coupler, '_mechanical_energy_kwh_m2_by_zone', lambda *a, **kw: {})
    c = Coupler.__new__(Coupler)
    c.runtime = {'outdoor_temperature': 10.}
    c.model = SimpleNamespace(version=1)
    c.weather = SimpleNamespace(temperature=np.full(8760, 10.))
    c.networkDict = {'zones': {'room': {'userName': 'room', 'zone_name': 'room', 'zone_area': 10., 'prjIndex': 1}},
                     'paths': {}, 'thermal': {'backend': '5r1c', 'ideal_hvac': False,
                         'coupling': {'max_iterations': 5, 'relaxation': 1., 'temperature_tolerance_c': .001,
                                      'flow_tolerance': .001, 'on_nonconvergence': 'error'}}}
    def hour(hoy, mode='ping-pong', iterations=3):
        c.ventilationTask(hoy, iteration=iterations, mode=mode)
        return c.runtime['last_airflow_result']
    return c, records, hour


@pytest.mark.parametrize('mode', ['ping-pong', 'onions', 'sequence'])
def test_hour_state_sources_and_flow_calls(rig, mode):
    c, r, hour = rig
    c.runtime['balance_preheating'] = True
    hour(5)
    c.runtime.pop('balance_preheating')
    snapshot = c.runtime['balance_preheat_snapshot']
    frozen = snapshot['matrix'].copy()
    with pytest.raises(ValueError):
        snapshot['matrix'][0, 1] = 1.
    preheat_project = Path(snapshot['result'].workspace.path) / 'project/model.prj'
    contents = preheat_project.read_bytes()
    before = len(r.native)
    start = len(r.steps)
    result1 = hour(6, mode)
    output1 = c.runtime['balance_last_output_state']
    first_count = len(r.steps)
    result2 = hour(7, mode)
    assert r.steps[start][1] == snapshot['state']
    assert r.steps[first_count][1] == (snapshot['state'] if mode == 'onions' else output1)
    assert c.runtime['balance_preheat_snapshot'] is snapshot
    np.testing.assert_array_equal(snapshot['matrix'], frozen)
    assert preheat_project.read_bytes() == contents
    if mode == 'sequence':
        assert len(r.native) == before
        assert result2.commands == () and result2.path_results == ()
        assert c.runtime['coupling_last_diagnostics']['contam_executed'] is False
        np.testing.assert_array_equal(result1.mass_flow_matrix_kg_s, result2.mass_flow_matrix_kg_s)
        assert result1.workspace.path != snapshot['result'].workspace.path
    else:
        assert len(r.native) > before
        # Every candidate within the first hour starts from the same state.
        assert all(row[1] is r.steps[start][1] for row in r.steps[start:first_count])


def test_sequence_reacts_to_current_weather(rig):
    c, r, hour = rig
    c.runtime['balance_preheating'] = True
    hour(0)
    c.runtime.pop('balance_preheating')
    state = c.runtime['balance_state']
    hour(1, 'sequence')
    cold = c.runtime['balance_state']
    c.runtime['balance_state'] = state
    c.runtime['outdoor_temperature'] = 30.
    hour(1, 'sequence')
    assert c.runtime['balance_state'].ta_c != cold.ta_c
    assert len(r.native) == 2


@pytest.mark.parametrize('mode', ['ping-pong', 'onions'])
def test_zero_preheat_starts_at_initial_temperature(rig, mode):
    c, r, hour = rig
    hour(0, mode)
    assert r.steps[0][1].ta_c == (20.,)
    hour(1, mode)
    starts = [s for h, s, _ in r.steps if h == 1]
    if mode == 'onions':
        assert starts[0].ta_c == (20.,)


def test_missing_preheat_is_error(rig):
    c, r, hour = rig
    with pytest.raises(ValueError, match='preheat'):
        hour(0, 'sequence')
    assert not r.native
    with pytest.raises(ValueError, match='preheat'):
        c.annualComfort(mode='sequence', preheat=0, start_hoy=0, end_hoy=1)
    assert not r.native


@pytest.mark.parametrize('failure', ['native', 'write', 'nonconvergence', 'timing'])
def test_failure_rolls_back_state_snapshot_and_result(rig, monkeypatch, failure):
    c, r, hour = rig
    hour(0)
    c.runtime['balance_preheating'] = True
    hour(1)
    c.runtime.pop('balance_preheating')
    state = c.runtime['balance_state']
    snapshot = c.runtime['balance_preheat_snapshot']
    result = c.runtime['last_airflow_result']
    prj = c.runtime['last_prj_file']
    content = Path(prj).read_bytes()
    if failure == 'native':
        r.native_fail = True
    elif failure == 'write':
        r.writer_fail = True
    elif failure == 'timing':
        original = Coupler._record_coupling_timing
        def fail(self, settings, kind, row):
            if kind == 'hours' and row['status'] != 'failed':
                raise OSError('timing write failure')
            return original(self, settings, kind, row)
        monkeypatch.setattr(Coupler, '_record_coupling_timing', fail)
    with pytest.raises((RuntimeError, OSError)):
        hour(2, iterations=1 if failure == 'nonconvergence' else 3)
    assert c.runtime['balance_state'] is state
    assert c.runtime['balance_preheat_snapshot'] is snapshot
    assert c.runtime['last_airflow_result'] is result
    assert c.runtime['last_prj_file'] == prj and Path(prj).read_bytes() == content


def test_input_change_invalidates_snapshot(rig):
    c, r, hour = rig
    c.runtime['balance_preheating'] = True
    hour(0)
    c.runtime.pop('balance_preheating')
    c.model.version = 2
    with pytest.raises(ValueError, match='preheat'):
        hour(1, 'sequence')
    hour(1, 'onions')
    assert c.runtime['balance_preheat_snapshot']['matrix'] is None


@pytest.mark.parametrize('mode', ['ping-pong', 'sequence', 'onions'])
def test_annual_preheat_rounds_peak_and_repeat_isolation(rig, mode):
    c, r, hour = rig
    first = c.annualComfort(iteration=3, preheat=2, mode=mode, start_hoy=0, end_hoy=1)
    snapshot = c.runtime['balance_preheat_snapshot']
    assert c.runtime['balance_preheat']['hoy'] == 1
    assert [h for h, _, _ in r.steps[:4]] == [1, 1, 1, 1]
    assert r.steps[2][1].ta_c != r.steps[0][1].ta_c  # warmup round advances
    r.steps.clear()
    second = c.annualComfort(iteration=3, preheat=2, mode=mode, start_hoy=0, end_hoy=1)
    assert first == second
    assert c.runtime['balance_preheat_snapshot'] is not snapshot
    assert r.steps[0][1].ta_c == (20.,)


def test_5r1c_occupant_heat_is_independent():
    model = BalanceModel()
    model.zone_ids = ('room',)
    model.index = {'room': 0}
    model.area = np.array([10.])
    model.programs = {'room': {}}
    model._program_value = lambda z, field, hoy, default: .1 if field == 'zone_ppsm' else 0.
    model.parameters = BalanceParameters(occupant_sensible_heat_w=120.)
    assert model.gains(0)['room']['internal_w'] == 120.
    assert module.OCCUPANT_SENSIBLE_HEAT_W == 75.


def test_sequence_failed_write_keeps_reference_project(rig):
    c, r, hour = rig
    c.runtime['balance_preheating'] = True
    hour(0)
    c.runtime.pop('balance_preheating')
    snapshot = c.runtime['balance_preheat_snapshot']
    state = c.runtime['balance_state']
    result = c.runtime['last_airflow_result']
    prj = Path(c.runtime['last_prj_file'])
    content = prj.read_bytes()
    r.writer_fail = True
    with pytest.raises(OSError):
        hour(1, 'sequence')
    assert c.runtime['balance_state'] is state
    assert c.runtime['last_airflow_result'] is result
    assert c.runtime['balance_preheat_snapshot'] is snapshot
    assert prj.read_bytes() == content


def test_preheat_ties_choose_first_hour(rig, monkeypatch):
    c, r, hour = rig
    thermal = c.buildBalanceModel()
    thermal.gains = lambda *a, **kw: {'room': {'internal_w': 1., 'solar_w': 0.}}
    monkeypatch.setattr(Coupler, 'buildBalanceModel', lambda *a, **kw: thermal)
    c.annualComfort(iteration=3, mode='sequence', preheat=1, start_hoy=0, end_hoy=1)
    assert c.runtime['balance_preheat']['hoy'] == 0


@pytest.mark.parametrize('mode', ['ping-pong', 'onions'])
def test_zero_preheat_annual(rig, mode):
    c, r, hour = rig
    c.annualComfort(iteration=3, mode=mode, preheat=0, start_hoy=0, end_hoy=1)
    assert c.runtime['balance_preheat']['rounds'] == 0
    assert r.steps[0][1].ta_c == (20.,)


def test_tail_mean_retains_one_step_per_hour(rig):
    c, r, hour = rig
    c.networkDict['thermal']['coupling']['on_nonconvergence'] = 'tail_mean'
    c.networkDict['thermal']['coupling']['relaxation'] = .25
    result = hour(0, iterations=1)
    assert not result.converged
    assert c.runtime['coupling_last_diagnostics']['accepted']
    assert c.runtime['coupling_last_diagnostics']['tail_samples'] == 1
    assert len(r.steps) == 1
    assert c.runtime['balance_state'].tm_c == c.runtime['balance_last_output_state'].tm_c

def test_startup_is_incremental_air_electricity(rig):
    c, _, _ = rig
    c._gain_cache = {}
    z = dict(zone_area=100., zone_c_temp=26., hvac_enabled=1.)
    values, starts = c._startup_cooling_schedule(
        z, range(6), [False, True, True, False, True, True],
        [29., 33., 33., 27., 38., 30.], [27., 26., 26., 28., 26., 26.],
        volume=300., cop=3.)
    assert starts == [False, True, False, False, True, False]
    np.testing.assert_allclose(values, [0., 1.205*1006.*300.*2/(3.6e6*3*100.), 0., 0., 0., 0.])
    values, starts = c._startup_cooling_schedule(
        z, [0, 1], [True, True], [34., 35.], [26., 26.], volume=300., cop=3.)
    assert values == [0., 0.] and starts == [False, False]
    with pytest.raises(ValueError, match="COP"):
        c._startup_cooling_schedule(z, [0], [True], [29.], [26.], volume=300., cop=0.)


@pytest.mark.parametrize('policy, expected', [
    ('interlocked', 0.), ('interior_only', -4.), ('concurrent', 2.)
])
def test_openings_signed_direction_and_exclusions(policy, expected):
    from MoosasPy.simulation.airflow.parser import AIR_DENSITY
    # 1 kg/s outside into A, 2 kg/s from B into A. A's outflow is not a gain.
    q = 3600./AIR_DENSITY
    exterior = {'kind': 'glazing', 'from': 'ambient', 'to': 'A',
                'forward_m3_h': q, 'reverse_m3_h': 5*q}
    interior = {'kind': 'skylight', 'from': 'A', 'to': 'B',
                'forward_m3_h': 3*q, 'reverse_m3_h': 2*q}
    result = Coupler._opening_sensible_w(
        [exterior, interior, dict(exterior, kind='leakage'), dict(exterior, is_mechanical=True)],
        {'A': 26., 'B': 24.}, {'A': True, 'B': False}, 32., policy)
    assert result['A'] == pytest.approx(1006.*expected)
    assert result['B'] == 0.


def test_wind_changes_do_not_clear_thermal_state():
    model = SimpleNamespace(spaceList=[])
    net = dict(paths={'window': dict(pressure=1., element={'operable': .1})})
    before = BalanceModel.input_signature(model, net)
    net['paths']['window']['pressure'] = -5.
    assert BalanceModel.input_signature(model, net) == before
    net['paths']['window']['element']['operable'] = .5
    assert BalanceModel.input_signature(model, net) != before


def test_free_running_vectorization_matches_scalar():
    from MoosasPy.simulation.airflow.balance import AirflowThermalBoundary
    b = BalanceModel()
    b.zone_ids = ('A', 'B')
    b.index = {'A': 0, 'B': 1}
    b.programs = {z: {'hvac_enabled': 0} for z in b.zone_ids}
    b.parameters = BalanceParameters()
    b.cm = np.array([1.2e7, 1.8e7])
    b.am = np.array([60., 75.])
    b.at = np.array([90., 120.])
    b.hem = np.array([12., 14.])
    b.hw = np.array([14., 18.])
    b.coupling = np.array([[0., 18.], [18., 0.]])
    flows = AirflowThermalBoundary.from_mass_matrix(
        b.zone_ids, [[0., .3, .1], [.2, 0., .3], [.2, .2, 0.]])
    gains = {'A': {'internal_w': 800.}, 'B': {'solar_w': 350.}}
    args = b.initial_state(), 50, 30., gains, flows
    fast, it = b.step(*args, ideal_hvac=False)
    scalar, ref = b.step(*args, ideal_hvac=True)
    assert it == ref
    for k in ('ta_c', 'ts_c', 'tm_c'):
        np.testing.assert_allclose(getattr(fast,k), getattr(scalar,k), rtol=1e-13)


@pytest.mark.parametrize('policy, correction', [('interlocked', 0.), ('concurrent', -.01)])
def test_coupled_hour_alignment_and_cooling_floor(rig, monkeypatch, policy, correction):
    c, _, _ = rig
    c._gain_cache = {}
    c.networkDict['zones']['room'].update(zone_name='Display', zone_c_temp=26., zone_ppsm=.1, hvac_enabled=1.)
    def energy(self, **kw):
        assert kw['start_hour'] == 100 and kw['hours'] == 3
        return {'room': dict(start_hour=100, temperature_hourly=[27.,26.,26.],
                              cooling_hourly=[.002,.01,.01], heating_hourly=[0.]*3,
                              Lighting_hourly=[.003]*3, cooling_cop=3., volume_m3=30.)}
    def comfort(self, **kw):
        c.runtime['opening_flows'] = {h:[{'from':'ambient', 'to':'room', 'kind':'glazing',
            'forward_m3_h': 3600., 'reverse_m3_h':0.}] for h in range(100,103)}
        return {'Display': dict(zone_area=10., Comfort=[1,0,0], Temperature=[29.,32.,32.],
                             ACH=[1.]*3, delta_t=[0.]*3, MechanicalVent=[0.]*3)}
    monkeypatch.setattr(Coupler, 'energyTask', energy)
    monkeypatch.setattr(Coupler, 'annualComfort', comfort)
    r = c.coupledTask(start_hoy=100,end_hoy=102,mode='ping-pong',
                      opening_policy=policy,energy_window=True)['Display']
    assert r['controlled_openings_closed'] == [False, policy=='interlocked', policy=='interlocked']
    assert r['startup_cooling_event'] == [False,True,False]
    assert r['opening_cooling_load'] == [0.,correction,correction]
    assert r['total_energy_vent'][1] == pytest.approx(.013 + correction + r['startup_cooling_load'][1])
    assert r['total_energy_vent'][2] == pytest.approx(.013 + correction)
