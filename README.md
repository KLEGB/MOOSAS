# MOOSAS

MOOSAS is a building-performance analysis and optimization toolkit for the
early design stage. This repository contains **MoosasPy**, its Python package
for geometry transformation, model exchange, and building-performance
simulation workflows.

## Features

- Transform GEO, OBJ, and STL geometry into a structured `MoosasModel`.
- Load and save RDF/Turtle, XML, JSON, and EnergyPlus IDF models.
- Export graph JSON and gbXML, with dedicated IFC conversion utilities.
- Analyze energy, radiation, daylight, and airflow, with explicit coupled
  workflows.
- Prepare weather data and manage native simulation workspaces.

## Requirements

- Python 3.10 or newer
- EnergyPlus 26.1 IDF input when using the IDF adapters
- A supported platform for workflows that invoke packaged native executables

Bundled CONTAM tools support Windows x86-64 and Linux x86-64. Native-tool
availability should be validated on the target platform before deployment.

## Installation

Install MoosasPy from the repository root:

```bash
python -m pip install .
```

For development, tests, and distribution tooling:

```bash
python -m pip install -e ".[dev]"
```

Verify the installation:

```bash
python -c "import MoosasPy; print(MoosasPy.__version__)"
```

## Quick Start

Transform geometry and save the resulting model:

```python
from MoosasPy.transform import TransformOptions, transform

options = TransformOptions(attach_shading=True)
model = transform("building.geo", options=options, stdout=None)

print(len(model.spaceList))
model.save("building.ttl")
```

For model formats, thermal settings, simulation workflows, and supported
exporters—including OpenFOAM—see the [MoosasPy usage documentation](doc/document.md).

## Building Templates

The template catalog is maintained separately in
[MOOSAS-BuildingTemplate](https://github.com/KLEGB/MOOSAS-BuildingTemplate).
MoosasPy bundles only the version-5 Office 3A template and its required office
schedule in `MoosasPy/db/template/`, so the default template works offline
without Git or network access. A complete catalog can be loaded explicitly
from a local checkout. New spaces do not automatically apply a template; select
one explicitly before building-energy, airflow, or daylight simulation.
Models store one self-contained snapshot per selected template; spaces store
the template ID, room key when needed, and explicit overrides. Per-space
template snapshots and earlier catalog formats are not supported.

A local catalog checkout can instead be passed as `template_path` to
`apply_building_template`, or as `library_path` to
`load_building_template_library`.

Energy and daylight consume the selected template's operating and envelope
parameters directly. Set `zone_room` on each space before applying a hospital
or residential template. Occupancy, equipment, and lighting schedules are
multiplied by their template densities before simulation. Heating and cooling
use one `hvac_availability` operating schedule (GB table C.0.6-1) and separate
setpoints (table C.0.6-2). `null` disables only that mode; the total HVAC
schedule gates both modes without changing their temperature targets.
Separate heating/cooling availability fields are not supported.
AFN internal gains use the same resolved operating values;
template envelope leakage and opening ratios are not wired to AFN yet.

## Development

Run the fast test suite from the repository root (heavy integration and
external-solver tests marked `slow` are excluded by default):

```bash
python -m pytest -q
```

Run the slow tier, or the full suite, before releases:

```bash
python -m pytest -q -m slow
python -m pytest -q -m "slow or not slow"
```

Build and validate distributions:

```bash
python -m build
python -m twine check dist/*
```

Versions are derived from Git tags matching `moosaspy-vMAJOR.MINOR.PATCH`.
Pushing a matching tag triggers the GitHub Actions release workflow, which
builds the wheel and source distribution and uploads them to a GitHub Release.

## License

MoosasPy is distributed under the PolyForm Noncommercial License 1.0.0
(noncommercial use only). See [LICENSE](LICENSE). For commercial licensing,
please contact the team below.

## Credits and Contact

Developed by the research team directed by **Prof. Borong Lin** at the Key
Laboratory of Eco Planning & Green Building, Ministry of Education, Tsinghua
University.

For collaboration: linbr@tsinghua.edu.cn

For technical questions: junx026@gmail.com, liyihui23@mails.tsinghua.edu.cn


### CONTAM–5R1C coupling modes

For `EnergyAirflowCoupler`, select the 5R1C backend with
`coupler.networkDict.setdefault("thermal", {})["backend"] = "5r1c"`.
`annualComfort(mode=..., preheat=1, timestep=1, iteration=3, ...)` supports:

| mode | Initial thermal state each hour | Mass flow | Advances state across hours |
|---|---|---|---|
| `ping-pong` | Previous committed state | CONTAM/5R1C alternating iterations | Yes |
| `sequence` | Previous committed state | Fixed preheat directional kg/s matrix | Yes |
| `onions` | Fixed preheat state | CONTAM/5R1C alternating iterations | No |

Preheat always runs full coupling at the first maximum-gain hour within the
requested interval, advancing from the preceding accepted preheat state.
Sequence requires at least one preheat round; the other modes allow zero,
starting from configured initial temperatures. All within-hour thermal
candidates advance one time step from the same initial Ta/Ts/Tm; they never
accumulate multiple time steps during convergence iterations.

Sequence freezes mass flow, not heat exchange: current outdoor temperature,
gains and interzone temperature differences remain active. Its result reports
zero CONTAM iterations/commands and diagnostics identify `contam_executed=false`.
The preheat matrix is copied read-only; hourly project files are separate copies.

The existing `iteration` cap, `thermal.coupling.max_iterations`, relaxation,
convergence tolerances, time budget and tail-mean/error exit policy still apply
to coupled modes. Accepted tail means remain marked `converged=false`.
State/snapshot/result references roll back on failed solving or output writes.
Every annual run resets its session; physical/network/configuration changes
invalidate the previous reference. Standalone `ventilationTask` requires a
valid preheat reference for sequence; ping-pong and onions can initialize a new
session from configured initial temperatures.

5R1C personnel sensible heat may be set independently, without changing the
shared occupant heat constant or the other energy backend:

```python
thermal = coupler.networkDict.setdefault("thermal", {})
thermal["backend"] = "5r1c"
thermal.setdefault("parameters", {})["occupant_sensible_heat_w"] = 120.0
```

The default remains 75 W/person. Building-specific material/solar multipliers
and per-room equipment/opening calibration are not embedded in these modes.
