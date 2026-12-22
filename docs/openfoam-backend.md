# OpenFOAM backend

OpenFOAM is optional. Everything except solving (CAD, SDF, meshes, case writing, GLB, UQ
sampling and meshing) runs without it. When it is available, geomcap writes cases on the
host with foamlib and runs OpenFOAM commands through one runner interface.

OpenFOAM is GPL software. geomcap never imports, links or vendors it; it runs in a
container or an external installation and exchanges case directories as files (see
`NOTICE`).

## Validated configuration

| Item | Value |
|---|---|
| Flavour and version | openfoam.com **v2512** |
| Image | `opencfd/openfoam-default:2512` |
| Image digest | `sha256:33fb575aa9980d2bc42fd58c75ae698c489293ba30c991380fe3f899c622f319` |
| Docker | engine 27.5.1 (Docker Desktop 4.38.0 on Windows 11) |
| Solver | `simpleFoam`, laminar, steady, incompressible |

All `openfoam`-marked tests and both examples were validated with this image
([`REPORT.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/REPORT.md) §2). Pull it once:

```bash
docker pull opencfd/openfoam-default:2512
# optional: pin by digest
docker pull opencfd/openfoam-default@sha256:33fb575aa9980d2bc42fd58c75ae698c489293ba30c991380fe3f899c622f319
```

The default image reference is pinned by digest
(`opencfd/openfoam-default:2512@sha256:33fb575a...f319`, `foam_runner.DEFAULT_IMAGE`). The
Docker probe rejects the backend if the local image's RepoDigests do not contain that digest,
and rejects an existing `geomcap-foam` container created from a different image (fix:
`docker rm -f geomcap-foam`; it is re-created from the pinned reference). The reason is in
`openfoam.probe_log()`. To use a different image, set `GEOMCAP_FOAM_IMAGE` to its reference.

## Runner interface

```python
from geomcap.discretize import openfoam

runner = openfoam.get_runner()      # DockerRunner, WslRunner or None; cached per process
print(runner.name, runner.flavour, runner.version)  # e.g. docker openfoam.com v2512

case = geo.to_openfoam("runs/my_case", level=1)     # = openfoam.write_case(geo, ..., route="A")
mesh = openfoam.mesh_case(case)                     # ok, check_mesh_failed, n_cells, log_paths
res = openfoam.run_case(case)                       # C_D, C_L, final_residuals, iterations,
                                                    # converged, wall_time_s, log_paths, flavour, version
```

`Runner` is a protocol with `name`, `flavour`, `version` and
`run(case_dir, argv, log_path, timeout=None) -> int`. Any object with that shape can be
passed as `runner=` to `mesh_case` and `run_case`.

### Backend order

`get_runner()` tries, in order:

1. **Docker** (`DockerRunner`). Used when the `docker` CLI responds, the image is present
   locally, and the OpenFOAM environment loads inside it.
   - One long-lived container, `geomcap-foam` by default, started from the image with
     `sleep infinity` as its entrypoint. Commands run with
     `docker exec geomcap-foam bash -lc ...`, because the image loads the OpenFOAM
     environment only in a login shell.
   - Each host case directory maps to its own directory `/cases/<name>-<hash>` on the
     container filesystem. There is **no bind mount**: `run()` copies the case in with
     `docker cp`, runs the command under `timeout -s KILL`, copies the whole case back and
     deletes the container copy. Concurrent cases are independent.
   - Before every run the container is started if stopped, or re-created from the image if
     it was removed, so the runner survives Docker restarts.
2. **WSL** (`WslRunner`, Windows only). Used when Docker is unavailable and an OpenFOAM
   installation is found inside the WSL distribution `Ubuntu`, driven as root
   (`wsl -d Ubuntu -u root -- ...`). Cases are copied to `/root/geomcap_cases`. This backend is
   implemented but was not exercised in the 0.1.0 validation.
3. **None.** Solver functions raise a clear error, `examples/run_pipeline.py` and
   `run_uq.py` stop with a message, and tests marked `openfoam` report as SKIPPED with the
   reason (`openfoam.probe_log()` lists what each probe found).

`get_runner()` never pulls an image, never starts Docker Desktop, and never does anything
that needs elevation or a reboot.

### Environment variables

| Variable | Effect |
|---|---|
| `GEOMCAP_FOAM_BACKEND` | `docker` or `wsl` to use only that backend; `none` to disable solving |
| `GEOMCAP_FOAM_IMAGE` | image reference (default `opencfd/openfoam-default:2512@sha256:33fb575a...f319`) |
| `GEOMCAP_MAX_WORKERS` | total budget of heavy worker processes or threads, default and hard cap 4, divided across pytest-xdist workers |
| `GEOMCAP_FOAM_CONTAINER` | container name (default `geomcap-foam`) |
| `GEOMCAP_RUNS_DIR` | root for generated files (default `./runs`) |

### Flavour detection

The flavour is detected from `$WM_PROJECT_VERSION`: `vNNNN` is openfoam.com, a plain number
is openfoam.org. Dictionaries are written for the detected flavour. The openfoam.org variants
were not run for 0.1.0. The post-release CFD study ran them on OpenFOAM 11
(`openfoam/openfoam11-paraview510:11`) after three fixes, and the level-1 C_D matched v2512's
to 5e-11 relative ([CFD accuracy study](studies/cfd-accuracy.md); [`docs/decisions/cfd-accuracy.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/docs/decisions/cfd-accuracy.md)
CFD-008). That image is driven with `docker_runner(image, container, env_script=..., user=...)`:
its login shell does not load OpenFOAM and its default user cannot create `/cases`, and
`get_runner()` sets neither option.

## Cases

### Route A: `CylinderChannel` (solved)

- A classy_blocks O-grid: four blocks around the cylinder plus one downstream block, one cell
  thick, `front` and `back` `empty`. The topology is identical for every theta inside the
  parameter bounds, so the mesh deforms smoothly.
- Three levels with refinement ratio 2: 2240, 8960 and 35840 cells (level 1 is the default
  and is used for UQ).
- Inlet `fixedValue` as a `nonuniform List<vector>` of the parabolic profile at the real
  inlet face centres (no runtime-compiled boundary conditions). Outlet fixed pressure.
  No-slip on `walls` and `body`.
- `forceCoeffs` with `magUInf 0.2`, `lRef 0.1`, `Aref 0.1 * w`, plus raw `forces`.
- Converged means: final initial residuals of Ux, Uy and p below 1e-6, C_D changing by less
  than 1e-6 over the last 200 iterations, exit code 0 and no FATAL in the log. The solve runs
  to `residualControl` 1e-8, then in chunks of 200 iterations until the C_D window criterion
  holds (at most 20 chunks) ([`DECISIONS.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/DECISIONS.md) L4-003).

### Route B: arbitrary STL

Background `blockMesh` and `snappyHexMesh` around the STL from `to_stl` (used for `Naca4`),
then `extrudeMesh`, `createPatch` and `transformPoints` to a one-cell-thick 2D mesh. It
passes `checkMesh` with no failed checks at three levels. The 0.1.0 gates do not solve it
([`DECISIONS.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/DECISIONS.md) L4-005); the post-release CFD study solves the NACA 2412 case at Re = 1000
on levels 0-2, with no published reference to compare against
([CFD accuracy study](studies/cfd-accuracy.md), CFD-007).

## Cost (0.1.0 validation machine, 8 logical cores)

| Level | Cells | Iterations | Solver time (s) |
|---|---|---|---|
| 0 | 2240 | 355 | 1.38 |
| 1 | 8960 | 414 | 8.12 |
| 2 | 35840 | 846 | 103.58 |

Solver times vary between runs ([`REPORT.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/REPORT.md) §6, N3.2). Importing classy_blocks takes tens of
seconds per fresh Python process, which each UQ worker pays once.

## Windows notes

- geomcap runs natively on Windows 11; WSL is not needed for the Python side.
- Install Docker Desktop (WSL 2 engine) and start it before running solver tests; geomcap
  will not start it for you. If Docker Desktop fails to start its VM with
  `Wsl/Service/RegisterDistro/CreateVm/ERROR_TIMEOUT`, `wsl --shutdown` followed by a
  restart of Docker Desktop recovered it during validation ([`DECISIONS.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/DECISIONS.md) D-005).
- Cases are copied with `docker cp`, not bind-mounted, which avoids Windows-filesystem
  permission and performance problems inside the container.
- Every OpenFOAM dictionary and script is written with LF line endings. Keep
  `.gitattributes` (`* text=auto eol=lf`) so Git does not convert them.
- Multiprocessing uses spawn: guard scripts that start workers with
  `if __name__ == "__main__":`.
- If the machine sleeps during a long solve, Docker Desktop may restart the container. The
  runner re-creates it on the next run, but an in-flight solve is lost and must be rerun.

## Troubleshooting

| Symptom | Check |
|---|---|
| `openfoam` tests SKIPPED | `docker image ls opencfd/openfoam-default`; is Docker running? `GEOMCAP_FOAM_BACKEND` unset? |
| `converged: False` | `log_paths` in the result; the residual and C_D-window values are in the returned dict |
| `checkMesh` failures | `log.checkMesh` in the case directory; Route A should never fail inside the parameter bounds |
| Stale container | `docker rm -f geomcap-foam`; the runner re-creates it |
