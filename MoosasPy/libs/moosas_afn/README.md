# MOOSAS airflow adapter

`MoosasAFN` converts MOOSAS network input into CONTAM projects and parses native
results. It is separate from the CONTAM installation in `../contam`.

Runtime executables are in `linux-x86_64/bin` and `windows-x86_64/bin`.
Source and the [build script](build.sh) live in this directory.

For automatically generated openings, `element.operable` is the fraction of
the original opening area. Both dimensions are scaled by its square root,
so the exported area is `pathHeight * pathWidth * operable`. Existing values
from the previous dimension-scaling convention must be squared to retain
their previous physical opening area. Calibrated manual elements and leakage
retain their own flow parameters.

The building template's `Envelope.window.opening_ratio`,
`Envelope.skylight.opening_ratio` and `Envelope.interior_wall.opening_ratio`
provide constant area fractions for inherited exterior windows, exterior
skylights and internal openings, respectively. Explicit opening settings,
closed openings and category-2 geometry retain their assigned operability.
The biCEM baseline snapshot's internal-opening area fraction in metadata is
also supported when the interior-wall property is absent.

From the repository root, `bash MoosasPy/libs/moosas_afn/build.sh` installs both x86-64
targets here. Use `stage /absolute/output/directory` to build candidates using
the same platform/bin layout without replacing the packaged executables.
