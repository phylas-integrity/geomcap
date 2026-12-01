# DECISIONS

Every deviation from the build specification (Part A), and every judgement call, with reason and evidence.
References to "the spec" ("spec Part A §N", "Part B §N", "SPEC L2") are to the original build specification; its technical content and a section map are in `docs/validation.md` (§9).
Entries are appended; do not rewrite other entries. Format: `## D-NNN <title>` then
**Decision**, **Reason**, **Evidence** (paths/numbers), **Owner**.

## D-001 Platform: Windows 11 native instead of WSL2 Ubuntu
**Decision.** Build and test natively on Windows 11 (native, not WSL2; 8 logical cores; Docker Desktop for OpenFOAM), in a dedicated repository (D-002).
**Reason.** No WSL2 Ubuntu distribution was available on the build machine (`wsl -l -v` listed only `docker-desktop`), and the amended spec allows a Windows-native build (spec Part B §1, §3).
**Evidence.** `wsl -l -v` output at the start of the build; spec Part B (`docs/validation.md` §3.2).
**Owner.** conductor

## D-002 Separate repository
**Decision.** `git init` in a dedicated directory; `git rev-parse --show-toplevel` returned that directory before the first commit.
**Reason.** geomcap is kept in its own repository, separate from any other working tree on the build machine.
**Owner.** conductor

## D-003 (withdrawn)
This entry concerned the build process only and has been removed from the public record. The number is kept so that later entries keep their IDs.

## D-004 Python and dependency versions
**Decision.** Python 3.12.9 (uv-managed CPython). All Part A target pins resolved on Windows as written: build123d 0.13.0, cadquery-ocp 8.0.1.1.0, gmsh 4.15.2, manifold3d 3.5.2, pytetwild 0.4.2, foamlib 1.10.5, classy-blocks 1.12.1. Unpinned packages are pinned to the versions resolved in `uv.lock`.
**Evidence.** `uv sync --python 3.12` succeeded; `uv.lock`.
**Owner.** conductor

## D-005 OpenFOAM runner order
**Decision.** Backends tried in order Docker Desktop -> WSL Ubuntu apt -> skip (Part B §4). Outcome recorded in D-0xx entries by L4.
**Evidence (conductor, backend bring-up).** Docker Desktop 4.38.0 attempts 1 and 2 failed: its `wsl --import docker-desktop` hit `Wsl/Service/RegisterDistro/CreateVm/ERROR_TIMEOUT` (`runs/logs/openfoam_backend/docker_attempt2.txt`). After `wsl --shutdown` (no elevation needed), route (b) was probed: `wsl --install -d Ubuntu --no-launch` succeeded and `wsl -d Ubuntu -u root -- uname -a` returned kernel 6.18.58.1-microsoft-standard-WSL2 (`runs/logs/openfoam_backend/wsl_route_b.txt`). Docker attempt 3, launched after the reset, reached engine 27.5.1 (`runs/logs/openfoam_backend/docker_attempt3.txt`). So route (a) Docker is the primary backend; route (b) was not used.
**Hypotheses, untested.** The CreateVm timeout coincided with low free memory while other workloads ran. No experiment isolated memory from a stale WSL service state, which `wsl --shutdown` cleared.
**Owner.** conductor

## D-006 Exact pins for previously unpinned dependencies
**Decision.** Pinned to the versions `uv.lock` had resolved: jax 0.12.1, jaxlib 0.12.1 (added as an explicit pin so jax and jaxlib cannot drift apart), numpy 2.5.5, scipy 1.18.1, trimesh 5.2.2, meshio 5.3.5, pyvista 0.49.3; dev group pytest 9.2.0, pytest-xdist 3.8.0, ruff 0.17.6. Re-locked (122 packages) and re-synced. `uv lock --check` passes.
**Evidence.** `pyproject.toml`, `uv.lock`.
**Owner.** architect

## D-007 Mesh patch structure
**Decision.** `Mesh.patches: dict[str, dict[str, ndarray]]`, patch name -> {meshio face cell type -> int64 connectivity into `points`}. Volume meshes keep boundary faces there. Surface meshes keep subsets of `cells`. Faces that matched no rule go under `"_untagged"`. meshio round trip uses gmsh conventions (`gmsh:physical` + `field_data`), with tags inlet..back = 1..6 and `domain` = 100.
**Reason.** This shape maps one-to-one onto Gmsh physical groups and OpenFOAM patches, supports mixed face types (tri/quad for Route A hexes), and needs no extra index arrays.
**Evidence.** `geomcap/core/mesh.py`, `tests/contract/test_mesh.py`.
**Owner.** architect

## D-008 Patch tagging by geometric rules
**Decision.** Patches are assigned to B-rep faces by ordered `PatchRule`s (plane / cylinder / any, absolute tol 1e-6 m, all sample points of a face must match, first match wins). CylinderChannel fluid: back z=0, front z=w, inlet x=0, outlet x=2.2, walls y=0 and y=0.41, body = cylinder (cx, cy, r) about z. Extrusion runs along +z from back to front. Rules are serialisable as JSON for the Gmsh worker.
**Reason.** Rules depend only on theta, so they are stable across theta and across kernels/meshers (Gmsh, pytetwild re-tagging, snappy), unlike face indices.
**Evidence.** `geomcap/shapes/cylinder_channel.py`, `docs/CONTRACT.md` section 4.
**Owner.** architect

## D-009 NACA 4-digit conventions
**Decision.** `theta = (m, p, t, alpha)`, alpha in radians, nominal NACA 2412 at alpha = 0 `(0.02, 0.4, 0.12, 0.0)`. LE at the origin, unit chord. Rotation is about the quarter chord (0.25, 0), and positive alpha is nose up (clockwise in x-y). Closed TE (-0.1036). Points are cosine spaced, `n` even, ordered TE -> upper -> LE -> lower, CCW, with no repeated point. `sdf` uses the `n_points` = 200 polyline. `boundary_points(n)` resamples that same polyline by arc length, so its points lie on phi = 0 for any n. Bounds: m [0, 0.09], p [0.1, 0.9], t [0.01, 0.30], alpha [-0.35, 0.35] rad. `fluid_brep()` returns `None`.
**Reason.** Nose-up-positive is the aerodynamic convention for a freestream along +x. The quarter chord is the standard moment reference. Resampling on the SDF polyline lets the contract test hold to 1e-12 and keeps the two velocity routes (L2) consistent.
**Evidence.** `geomcap/shapes/naca4.py`; `tests/contract/test_protocol.py::test_naca_alpha_convention_nose_up`, `test_naca_points_layout` (NACA 0012 polygon area at n=400 is within 1e-4 relative of the closed-form integral).
**Owner.** architect

## D-010 Minimal diff primitives written at Phase 0
**Decision.** The architect wrote `diff/sdf.py` (safe_norm, circle, box, exact polygon SDF with even-odd sign, union/intersection/difference, polygon_area, resample_closed_polyline) so that `sdf()`/`boundary_points()` work at Phase 0. `indicator.py` and `velocity.py` are stubs with frozen signatures. L2 owns `diff/` from Phase 1 and must keep these signatures.
**Reason.** The Phase 0 gate requires working `sdf`/`boundary_points` for protocol conformance.
**Owner.** architect

## D-011 SDF meaning in 3D and CylinderChannel solid
**Decision.** `sdf()` is the 2D cross-section signed distance, independent of z (the SDF of the infinite extrusion). Points may be (...,2) or (...,3). For CylinderChannel the solid is the cylinder, so sdf is the circle SDF and ignores channel walls. `boundary_points` returns z = 0.
**Reason.** Spec: 2D problems are extruded along z. Downstream consumers (bridges, mask) work on x-y grids.
**Owner.** architect

## D-012 Heavy-method delegation and domain keyword
**Decision.** Shapes delegate heavy methods through lazy imports (`shapes/_base.py`) to frozen lane functions (`docs/CONTRACT.md` section 5). Added keyword-only `domain` to surface_mesh/volume_mesh/to_step/to_stl. The volume_mesh default domain is "fluid" for CylinderChannel and "solid" for Naca4. Meshing goes through a STEP cache at `runs/cache/<shape>/<theta_key>/<domain>.step`, written atomically. `brep()`/`fluid_brep()` return `build123d.Solid`. `to_stl`'s `h` is the OCCT linear deflection, and meshing `h` is the Gmsh MeshSizeMax.
**Reason.** The Protocol signatures stay exactly as in the spec, while one geometry object can still produce both the solid and the fluid domain.
**Owner.** architect

## D-013 Test infrastructure
**Decision.** `--import-mode=importlib` so lane test files can share basenames. `--strict-markers`, with markers `openfoam` and `slow`. `openfoam` is NOT deselected by default: `tests/conftest.py` skips those tests visibly, with the reason, unless `discretize.openfoam.get_runner()` returns a runner. Import-isolation tests also forbid `cadquery`, `classy_blocks`, `pytetwild` in `diff/`/`uq/`, and gmsh outside `gmsh_worker.py`, foamlib/classy_blocks outside `openfoam.py`/`foam_*.py`.
**Owner.** architect

## D-014 LICENSES.md scope and rules
**Decision.** `tools/gen_licenses.py` covers the full transitive runtime closure of geomcap from `uv.lock` (all platforms, with requested extras), plus the dev-group closure in a separate table. Precedence: License-Expression > License classifier (mapped to SPDX by a table in the script) > License field (accepted only if it is an exact SPDX id). Rows are flagged VERIFY when nothing is declared, when a classifier does not pin the version (e.g. "BSD License"), when several classifiers are present, when the License field is free text, or when the package is not installed on win32. No licence facts were written from memory. The header points out that the cadquery-ocp metadata says Apache-2.0 while its wheel bundles OCCT, whose licence that metadata does not state.
**Evidence.** `LICENSES.md` (115 runtime + 6 dev rows, 24 flagged at generation).
**Owner.** architect

## D-015 Mesh file default: binary Gmsh 2.2
**Decision.** `write_mesh(..., ".msh")` writes binary `gmsh22`.
**Reason.** Tested with meshio 5.3.5 on this machine. ASCII gmsh22 with point data fails on read-back ("string or file could not be read to its end due to unmatched data" in `_read_data`). The gmsh 4.1 writer refuses to write without `gmsh:dim_tags`. Binary gmsh22 round-trips points, physical tags, field_data and point data exactly. `read_mesh` reads any format meshio reads, including Gmsh 4.1 files written by Gmsh itself.
**Evidence.** Probe output of all four format/binary combinations, reproduced by `tests/contract/test_mesh.py::test_volume_mesh_round_trip[.msh]`.
**Owner.** architect

## D-016 OpenFOAM backend image and flavour
**Decision.** Solver backend (a) is Docker, image `opencfd/openfoam-default:2512`, digest `sha256:33fb575aa9980d2bc42fd58c75ae698c489293ba30c991380fe3f899c622f319`, 1,530,277,139 bytes. Flavour openfoam.com, `WM_PROJECT_VERSION=v2512`. Tools come from `/usr/lib/openfoam/openfoam2512/platforms/linux64GccDPInt32Opt/bin/`, and the environment loads only in a login shell (`bash -lc`). `foamVersion` is not on PATH in this image, so flavour detection uses `$WM_PROJECT_VERSION`.
**Evidence.** `runs/logs/openfoam_backend/docker_pull.txt`, `runs/logs/openfoam_backend/image_probe.txt`.
**Owner.** conductor

## D-017 Host sleep interrupted the build; temporary keep-awake
**Decision.** For the remainder of the build the conductor holds a process-scoped `SetThreadExecutionState(ES_CONTINUOUS|ES_SYSTEM_REQUIRED)` request, a background PowerShell loop logged in `runs/logs/keepawake.txt`. No power settings were changed, and the request ends with that process.
**Evidence.** Windows System log: Kernel-Power event 42 (sleep) at 2026-11-29 02:40:52, then Power-Troubleshooter event 1 (wake) at 2026-11-30 07:55:09. The L4 gate log `runs/logs/l4/gate_pytest.txt` stops at 02:40 mid-test. The L3/L5 pytest processes started 2026-11-28 23:09–23:13 survived and resumed. The `geomcap-foam` container restarted on wake. The L4 lane's two stream stalls coincide with the sleep window.
**Owner.** conductor

---

# Lane decision logs (merged verbatim by the conductor from docs/decisions/)


<!-- merged from docs/decisions/L1.md -->

# L1 decisions

Lane L1 appends entries here (format of DECISIONS.md, numbered L1-001, L1-002, ...).
The conductor merges them into DECISIONS.md.

## L1-001 NACA cross-section is the polyline through `naca4_points`
**Decision.** `build.naca4_solid(theta, w, n)` builds the cross-section with
`BRepBuilderAPI_MakePolygon` through the `n` points of `naca4_points(theta, n)` (straight
edges, closed), makes a planar face and extrudes it by `w` along +z
(`BRepPrimAPI_MakePrism`). No spline. The solid has `n + 2` faces (`n` planar lateral faces
tagged `body`, plus `back`/`front`). Polyline edges shorter than 1e-7 m (OCCT
`Precision::Confusion`) raise `ValueError`.
**Reason.** The B-rep cross-section is then exactly the polygon that the JAX SDF
(`polygon_sdf`) and `polygon_area` use, so the L1 gate (relative 1e-4) and the L2 SDF
cross-check compare the same set. The architect flagged spline fitting as a risk.
**Evidence.** `runs/logs/l1/test_gate3_naca4_area_matches_jax_polygon_area.json`
(10 cases: 5 thetas incl. alpha = +0.2, +0.35, -0.35 rad, n = 200 and 60).
**Owner.** L1

## L1-002 Solids built with OCP primitives, returned as `build123d.Solid`
**Decision.** Cylinder: `BRepPrimAPI_MakeCylinder` (axis +z, z in [0, w]). Fluid:
`BRepPrimAPI_MakeBox([0,2.2]x[0,0.41]x[0,w])` cut by the cylinder (`BRepAlgoAPI_Cut`), then
the unique solid is extracted. Every builder checks `BRepCheck_Analyzer` before returning.
`cylinder_channel_fluid` raises `ValueError` unless the cylinder lies strictly inside
the channel. OCCT model units are metres (no scaling).
**Reason.** Direct OCCT calls give exact analytic faces (planes, one cylindrical face) and
avoid build123d's mm-centric defaults. Face classification by the contract patch rules is
tested in `tests/l1_cad/test_l1_gate.py::test_faces_classified_by_patch_rules`.
**Owner.** L1

## L1-003 STEP units: metres, statics set per call
**Decision.** `write_step` writes `SI_UNIT($,.METRE.)` with unscaled coordinates. OCCT 8 /
OCP 8.0.1 does not expose `DESTEP_Parameters` to Python, and setting
`StepData_StepModel.SetLocalLengthUnit/SetWriteLengthUnit` on the writer's model did not
change the file header (still `.MILLI.`). So `write_step` sets the statics
`write.step.unit = M` and `xstep.cascade.unit = M` for the duration of the call and restores
the previous values in `finally`. `read_step` uses the per-object
`STEPControl_Reader.SetSystemLengthUnit(1000.0)` (metres in mm) after `ReadFile`, so files in
any unit come back in metres and no global reader state is used. `IGESControl_Reader` has
no `SetSystemLengthUnit` in OCP 8, so `read_iges` sets `xstep.cascade.unit = M` around
`TransferRoots` and restores it (tested by `test_iges_import_heals_to_solid`, volume of a
metre IGES cylinder to 1e-6 relative).
**Evidence.** Probe on this machine: a 2 x 1 x 0.5 box written with the default statics
reads back with volume 1.0 but its file says millimetres; a metre file read with default
statics has volume 1e9; with `SetSystemLengthUnit(1000.0)` both a metre and a millimetre
file read back correctly (1.0 and 1e-9). Gate 1 asserts the METRE unit line in every file
(`runs/logs/l1/test_gate1_step_round_trip_volume_and_area__*.json`).
**Consequence for L3.** Gmsh's OCC importer converts STEP to millimetres by default:
the same metre box imported with gmsh 4.15.2 had bounding box up to (2000, 1000, 500);
with `gmsh.option.setString("Geometry.OCCTargetUnit", "M")` it was (2, 1, 0.5). The Gmsh
worker must set `Geometry.OCCTargetUnit = "M"`.
**Owner.** L1

## L1-004 Heal pipeline and report fields
**Decision.** `heal`: measure -> `BRepBuilderAPI_Sewing(tol)` -> `ShapeFix_Shape`
(precision `tol`) -> every loose closed shell -> `BRepBuilderAPI_MakeSolid` + `ShapeFix_Solid`
(orients outward) -> measure -> `BRepCheck_Analyzer`. Free edge = non-degenerated edge with
exactly one adjacent face that is not a seam of that face. `n_faces_fixed` = input faces no
longer present (`IsSame`) in the output. Added report fields (defaults, minimum fields
unchanged): `n_faces_before`, `n_faces_after`, `n_shells_after`, `volume_after`. Result is a
`build123d.Solid` if exactly one closed solid results, else a `Compound`. Healing an already
valid solid re-sews it (reports `n_faces_fixed` > 0 for faces sewing rebuilt) and keeps the
volume to 1e-12 relative.
**Evidence.** `runs/logs/l1/test_gate4_heal_unsewn_shell_gives_valid_closed_solid__*.json`
(box faces deep-copied apart: 24 free edges in, 0 out, as an in-memory shell, an in-memory
compound, and a STEP file of loose faces).
**Owner.** L1

## L1-005 STL tessellates a copy
**Decision.** `write_stl` copies the shape (`BRepBuilderAPI_Copy`, without mesh) and runs
`BRepMesh_IncrementalMesh(h, relative=False, angular_deflection)` on the copy, so the
caller's shape keeps no triangulation and repeated calls with different `h` are independent.
**Owner.** L1

## Hypotheses, untested
- An interpolating spline through the same points would make the B-rep area differ from the
  polygon area by an amount that shrinks with `n`; not measured, since L1-001 uses the polyline.
- Very large `n` (thin sections, `t` near 0.01) can make TE-adjacent edges shorter than
  1e-7 m; `naca4_solid` raises in that case. The largest safe `n` was not measured.


<!-- merged from docs/decisions/L2.md -->

# L2 decisions

Lane L2 appends entries here (format of DECISIONS.md, numbered L2-001, L2-002, ...).
The conductor merges them into DECISIONS.md.

## L2-001 Polygon SDF sign: segment-interior perpendicular distance, even-odd at vertices
**Decision.** `polygon_sdf` keeps its signature and magnitude (minimum point-segment
distance). When the nearest point lies strictly inside a segment, the value is now the
signed perpendicular distance to that segment's line, oriented by the sign of the shoelace
area (stop-gradient). When the nearest point is a vertex, the sign still comes from the
even-odd crossing rule.
**Reason.** With the Phase-0 form `sign * sqrt(d2)`, both the gradient and the sign are
undefined on the polyline itself (d2 is round-off, so its direction is effectively random).
That broke `normals` and the implicit velocity at the points from `boundary_points`, which
lie exactly on phi = 0 by contract. The perpendicular form is smooth through phi = 0. Its
x-gradient is the exact unit segment normal, and its theta-gradient is the exact normal
velocity of the piecewise-linear boundary. For a simple polygon both sign rules agree. The
nearest-segment foot point is reached without crossing the boundary, so the side is
the local orientation side.
**Evidence.** `tests/l2_diff/test_sdf_extras.py::test_polygon_sign_matches_even_odd` (both
orientations, 3000 points). Naca4 routes (a) and (b) agree, `runs/logs/l2/test_naca_velocity_routes_agree__*.json`.
Contract tests `tests/contract` still pass.
**Owner.** L2

## L2-002 Polygon SDF chunking
**Decision.** `polygon_sdf(x, vertices, *, chunk=None)`: the query points are flattened.
Above `POLYGON_CHUNK = 2048` points they are padded and processed with `jax.lax.map` in
chunks, so peak temporaries are O(chunk * M) instead of O(N * M). It stays jit-, grad- and
vmap-compatible.
**Evidence.** `test_sdf_extras.py::test_polygon_chunking_is_exact_and_differentiable`
(chunked equals unchunked to 1e-15 abs, max observed 4.4e-16 from XLA fusion order; gradients to 1e-12).
**Owner.** L2

## L2-003 Velocity at undefined normals
**Decision.** Where `grad_x phi = 0`, `normals` returns 0 and `normal_velocity_implicit`
returns 0, with no NaN. Exactly at a polygon vertex, such as the Naca4 TE (boundary point 0),
the distance gradient is 0. Gate 2 for Naca4 therefore excludes boundary points within
1e-9 of a vertex and logs the count.
**Owner.** L2

## L2-004 Gate 5: "tessellation at size h"
**Decision.** `h` = `geometry.default_h`. The OCCT tessellation is `BRepMesh_IncrementalMesh` on
L1's solid, with absolute linear deflection h/20 and angular deflection 0.5 rad. `d` is
computed in NumPy (independent of `geomcap.diff`), from the boundary loop of the z = 0 face
triangulation. The value at deflection = h is logged as information.
**Reason.** The SPEC does not define "size h". With linear deflection = h, the chord error of
a circle alone can approach min(h, r(1 - cos 0.25)) = 1.55e-3 m > h/10 = 5e-4 m at r = 0.05.
The gate would then measure OCCT's deflection setting, not whether the SDF matches the CAD.
Deflection h/20 bounds the tessellation error by h/20, which leaves half the h/10 budget for a
real mismatch (centre, radius, alpha sign, rotation centre, orientation). The tolerance
h/10 is unchanged.
**Evidence.** `runs/logs/l2/test_sdf_matches_occt_tessellation__*.json`. CylinderChannel at
3 theta: max |phi - d| = 1.20e-4 to 1.22e-4 m against h/10 = 5e-4 m (41 to 49 polyline
nodes). The informational run at deflection = h gives 3.0e-4 to 4.3e-4 m, which would also
pass, so OCCT's actual chord error is well below the a-priori bound used in the reasoning above.
Naca4 at 3 theta: 2.8e-17 to 5.6e-17 against 1e-3, because L1 builds the section as a
polyline through the same `naca4_points` (n = 200), so tessellation and SDF share vertices.
`sign_mismatches` (45 to 50 of 10^4, cylinder only) are band samples between the chord and
the arc, where the two signs legitimately differ. They are not a defect.
**Owner.** L2

## L2-005 Gate 4: FD step and functional
**Decision.** The functional is `J = sum g(x) chi(x, theta) h^2` with a non-uniform weight g, so that no
derivative vanishes by symmetry. The central FD step is `delta_j = 1e-5 (upper_j - lower_j)`.
For CylinderChannel: grid h = r/40 = 1.25e-3 on [0.05, 0.35]^2. For Naca4 (theta =
(0.02, 0.4, 0.12, 0.1)): h = 0.005 on [-0.1, 1.1] x [-0.3, 0.3]. eps = 1.5 h. FD at 10 delta
and delta/10 is logged.
**Reason.** delta/eps is about 1e-4, so truncation is ~1e-8 relative. Round-off is
eps_mach J / delta, about 1e-11 relative.
**Owner.** L2


<!-- merged from docs/decisions/L3.md -->

# L3 decisions

Lane L3 appends entries here (format of DECISIONS.md, numbered L3-001, L3-002, ...).
The conductor merges them into DECISIONS.md.

## L3-001 Worker protocol and face classification
**Decision.** `gmsh_worker` imports the STEP with Gmsh's OCC kernel, classifies every B-rep surface with `classify_face` on these sample points: all vertices, the parameter midpoint of every bounding curve, and the surface's mid-parameter point. That is the contract minimum (vertices plus one interior point) plus the curve midpoints, which makes classification stricter. One physical surface group per patch name (tag `patch_tag(name)`) is created. Unmatched surfaces go to a physical group named `_untagged`, so they are never dropped silently. dim 3 adds volume group `domain` (100). The output is binary MSH 2.2 (D-015). Gmsh options: `General.NumThreads=1` (shared machine), `Mesh.Algorithm=6`, `Mesh.Algorithm3D=1`, `MeshSizeMax=h`. Each job runs in a fresh `sys.executable -m geomcap.discretize.gmsh_worker --job job.json` subprocess. The job JSON and `<out>.report.json` sit next to the `.msh`.
**Reason.** CONTRACT §4 and §5.3. Keeping `_untagged` as a real group lets `Mesh.patches[UNTAGGED]` show the failure instead of the faces disappearing from the output.
**Owner.** L3

## L3-002 STEP length unit: Gmsh `Geometry.OCCTargetUnit = "M"`
**Decision.** The worker sets `Geometry.OCCTargetUnit` to `"M"` by default (job key `occ_target_unit` overrides it).
**Reason.** Probe on this machine (gmsh 4.15.2): a 2.2 x 0.41 x 0.01 box exported by build123d with the default `unit=MM` imports as 2.2 (target "" or "MM") or 0.0022 (target "M"). Exported with `unit=M`, the file declares mm and holds the coordinates x1000, and it imports as 2200 (target "" or "MM") or 2.2 (target "M"). L1's `io.write_step` writes metre STEP (L1-003, `write.step.unit = M`), so "M" returns SI metres. Tests build their own STEP fixtures with `export_step(unit=Unit.M)` for the same reason. A unit mismatch would show up as a ~1e9 volume error in gate 3, so it cannot pass silently.
**Owner.** L3

## L3-003 Orientation and boundary reconstruction
**Decision.** Surface meshes: unused nodes are dropped. Triangles are re-wound consistently and outward with trimesh `fix_winding` + `fix_inversion`. This only flips rows, and the code asserts the triangle vertex sets are unchanged, so it cannot close a hole. Volume meshes: the boundary is recomputed from the tets (faces used by exactly one tet, wound outward w.r.t. their tet) and labelled by vertex-set match against the worker's patch triangles. Any boundary face found in no patch goes to `_untagged`. Gmsh tets are NOT reordered: `n_inverted` reports Gmsh's own orientation. `check_surface` uses `trimesh.Trimesh(process=False)`, so no vertex merging can hide unshared nodes.
**Reason.** Gmsh winds each surface by its own parametrisation, not by the solid. The gate's "no untagged boundary face" is checked against the true tet boundary, not only against what the worker tagged.
**Owner.** L3

## L3-004 Routing in `volume_mesh` and the pytetwild fallback
**Decision.** `volume_mesh` first runs a Gmsh surface triangulation and `check_surface`. If that is not watertight, or if the Gmsh 3D job then fails, it calls `tetwild_from_surface` on that surface (when `fallback=True`). The route, reason and checks go to `<out>.route.json` and to the keyword-only `report` dict. pytetwild runs with `edge_length_abs = h` and envelope `epsilon_abs = h/10` (passed as relative `epsilon = epsilon_abs / bbox_diag`). Its default 1e-3 x diagonal would be 2.2 mm on the 0.01 m-thick channel. If the majority of fTetWild tets have negative signed volume, columns 1 and 2 are swapped for all tets (a convention change, recorded in the report as `swapped_orientation`). Boundary faces of the tetwild mesh are tagged by the patch rules with tolerance widened to `epsilon_abs`, then by the nearest input triangle's patch, else `_untagged`.
**Reason.** Contract §5.3 ("if Gmsh fails or the surface is not watertight"). The extra 2D pass is cheap compared with 3D and gives the watertightness evidence the routing decision needs.
**Owner.** L3

## L3-005 Quality metric
**Decision.** Tet scaled Jacobian = `sqrt(2) * 6V / max over corners of (product of the 3 edge lengths at that corner)`. It is 1 for the regular tet and <= 0 for inverted or degenerate tets. `n_inverted` counts tets with signed volume <= 0. For triangle meshes, `mesh_quality` reports `(2/sqrt 3) * min corner sine` (1 for equilateral) and counts zero-area triangles as inverted.
**Owner.** L3

## L3-006 Gate 3 domain choice
**Decision.** Volume convergence is gated on the CylinderChannel SOLID (h = 0.01, 0.005, 0.0025, 0.00125 m) and on the CylinderChannel FLUID (h = 0.04, 0.02, 0.01 m).
**Reason.** The solid is the stringent case: its whole lateral boundary is curved, and the polygonal error is about (h/r)^2 / 6 relative, with nothing to dilute it. The fluid is the domain used downstream. It carries the same circle error, diluted by the fluid-to-cylinder area ratio (~115), plus any error from the planar walls (which should be none). Naca4 is not gated: if L1 builds it from the polyline, its faces are planar and the mesh volume is exact to round-off, so the test would say nothing.
**Owner.** L3

## L3-007 Observation: slivers in thin extrusions
**Decision.** No change in Phase 1. The quality gate needs no inverted cell and a reported minimum scaled Jacobian, and every mesh meets it. Gmsh's default 3D Delaunay plus its default optimiser leaves near-degenerate tets where the thickness w = 0.01 m is comparable to h (one or two tet layers).
**Evidence.** Fixture run: min scaled Jacobian 7.998e-4 on the CylinderChannel fluid at h = 0.01 (65651 tets) and 2.507e-4 on the Naca4 solid at h = 0.01. The cylinder solid gives 0.166 to 0.311, and the fluid at h = 0.02 and 0.04 gives 0.211 and 0.118 (`runs/logs/l3/test_gate4_quality_no_inverted__*.json`). Final gate run, geometry source (L1 STEP): minimum scaled Jacobian 4.65e-5 on the fluid at h = 0.04, 0.211 at h = 0.02 and 6.27e-4 at h = 0.01; 6.44e-5 on the Naca4 solid at h = 0.01; 0.162 to 0.311 on the cylinder solid. Every mesh has n_inverted = 0.

### Hypotheses, untested
- `Mesh.OptimizeNetgen = 1`, or an h no larger than w/2, would raise the minimum scaled Jacobian of the thin domains. This was not run.

## L3-008 Final gate run interrupted by system sleep
**Decision.** The single failure in `runs/logs/l3/gate_pytest.txt` (`test_gate5_tetwild_fallback_punched_step[fixture]`) was rerun without any code change. The rerun output is in `runs/logs/l3/gate_pytest_rerun_gate5.txt`.
**Evidence.** The failure was `subprocess.TimeoutExpired` from the Gmsh worker, with remaining timeout `-103469.5 s`, so the wall clock advanced about 28.7 h during one call. The Windows System log shows Kernel-Power 42 (entering sleep) at 2026-11-29 02:40:52 and Power-Troubleshooter 1 (resume) at 2026-11-30 07:55:09. The same test passed in the earlier fixture-only run (19/19) and on the geometry source in the final run. The whole run took 118723 s (32.98 h) of wall time.
**Owner.** L3


<!-- merged from docs/decisions/L4.md -->

# L4 decisions

Lane L4 appends entries here (format of DECISIONS.md, numbered L4-001, L4-002, ...).
The conductor merges them into DECISIONS.md.

## L4-001 Runner backends and container layout
**Decision.** `geomcap/discretize/foam_runner.py` holds the `Runner` protocol,
`DockerRunner`, `WslRunner` and `get_runner()` (re-exported from `openfoam.py`).
Docker: image `opencfd/openfoam-default:2512` (digest
`sha256:33fb575aa9980d2bc42fd58c75ae698c489293ba30c991380fe3f899c622f319`), one container
`geomcap-foam` started with `--entrypoint sleep ... infinity`, commands via
`docker exec geomcap-foam bash -lc` (the OpenFOAM environment is only loaded in a login
shell). Each host case maps to `/cases/<dirname>-<sha1(abs path)[:12]>` in the container
(no bind mount); `run()` copies the case in (`docker cp`), runs the command under
`timeout -s KILL` (so a timeout also kills the process inside the container), copies the
whole case back and deletes the container copy. Concurrent cases are independent.
`get_runner()` is `lru_cache`d, never pulls an image (it returns None if the image is
absent), never launches Docker Desktop, never touches UAC; it takes ~3 s on this machine.
`GEOMCAP_FOAM_BACKEND=none|docker|wsl` overrides the order. `WslRunner` is implemented but
unused (WSL Ubuntu has no OpenFOAM, so its probe returns None).
**Reason.** Spec Part B §4 and the conductor's brief. Flavour detected from
`$WM_PROJECT_VERSION` (`v2512` -> openfoam.com).
**Evidence.** `runs/logs/l4/gate_pytest.txt` (all `openfoam` tests ran, none skipped).
No Docker Desktop failure occurred during this lane's work.
**Owner.** L4

## L4-002 Route A block topology and levels
**Decision.** Five blocks: a 4-block O-grid between the cylinder and the square
`[0, cx + 0.2] x [0, 0.41]` (its left side is the inlet; inner corners are the circle
points towards the square corners), plus one downstream block to `x = 2.2`. Cell counts and
total expansion ratios depend only on the level: level 0 `n_c = 20` per O-grid side,
`n_r = 18` radial (expansion 6 towards the cylinder), `n_d = 40` downstream (expansion 5);
each level doubles every count (refinement ratio 2): 2240 / 8960 / 35840 cells. Vertex
coordinates are smooth in theta; the topology (blocks, arcs, counts, gradings, patches) is
identical over the whole parameter box (tested on the nominal point and all 8 corners).
blockMeshDict is written by classy_blocks and converted to LF.
**Reason.** Spec §5 L4 Route A. Refinement ratio 2 at fixed expansion gives geometrically
similar meshes for Richardson extrapolation; the middle level stays cheap for L5.
**Evidence.** `tests/l4_openfoam/test_case_static.py::test_block_topology_identical_across_theta`,
`::test_blocks_valid_over_parameter_box`; checkMesh numbers in
`runs/logs/l4/test_checkmesh_clean_route_a_and_b.json`.
**Owner.** L4

## L4-003 Solver settings and convergence protocol
**Decision.** `simpleFoam`, `simulationType laminar`, `nu 1e-3`, SIMPLEC (`consistent yes`),
U relaxation 0.9, `nNonOrthogonalCorrectors 2`, `bounded Gauss linearUpwind grad(U)`,
Gauss linear elsewhere, linear solvers to 1e-12 absolute. Inlet `fixedValue` with a
`nonuniform List<vector>` of `inlet_velocity(y)`: `write_case` writes it from the analytic
face centres; `mesh_case` recomputes the centres from `constant/polyMesh` (OpenFOAM's
face-centre formula) and rewrites the list (the analytic and real centres agree to < 1e-12
and in the same order). `Allsolve` runs in two phases: (1) until `residualControl` p, U
`1e-8` (or `max_iter`), (2) chunks of 200 further iterations with `residualControl`
removed, repeated until max - min of C_D over the last 200 iterations is < 1e-6 (cap: 20
chunks), so the window is always evaluable (>= 200 iterations after phase 1) and is given
room to be met. The spec criterion is then re-evaluated by `run_case`: final initial residuals of Ux, Uy, p
< 1e-6 AND max - min of C_D over the last 201 values (200 iterations) < 1e-6.
**Reason.** With `residualControl` alone SIMPLEC stopped after 115-165 iterations, before a
200-iteration window existed; stopping at 5e-7 left a C_D drift of 1.95e-6 over the next
200 iterations at level 1 (tried, failed the criterion; this is the converged=False result L6 saw: 365 iterations, residuals ~9e-13, C_D change 1.95e-6), 1e-8 met it in a single 200-iteration extension (C_D change 3.6e-8); the adaptive chunk loop was added so that a slower case keeps iterating instead of stopping unconverged. With
`nNonOrthogonalCorrectors 0` level 2 did not converge (U relaxation 0.9: residuals stuck at
~0.3 for 2800 iterations, C_D -> 298; 0.7 and 0.5: diverged in 200-300 iterations). With 2
correctors level 2 converges in ~650 + 200 iterations. Non-orthogonal correctors change the
iteration path, not the converged discrete solution.
**Evidence.** Gate JSONs in `runs/logs/l4/`; `converged`, `cd_change_last_window` and
`final_residuals` are recorded per solve.
**Owner.** L4

## L4-004 forceCoeffs definition check
**Decision.** `forceCoeffs` with `rho rhoInf; rhoInf 1; magUInf 0.2; lRef 0.1;
Aref 0.1*w; dragDir (1 0 0); liftDir (0 1 0)`, plus a raw `forces` function object.
**Reason.** Spec: C_D = 2 F_D / (rho 0.2^2 0.1) per unit depth. forceCoeffs divides the
slab force by 0.5 rho U^2 Aref = 0.5 rho U^2 0.1 w, which is the same thing.
**Evidence.** `runs/logs/l4/test_force_coeffs_definition_matches_raw_forces.json`: on the
finest level, forceCoeffs C_D and 2 (F_x / w) / (0.2^2 0.1) from `force.dat` agree to
5.0e-11 relative (C_L: 5.0e-11).
**Owner.** L4

## L4-005 Route B: snappyHexMesh in a slab, then extrudeMesh to 2D
**Decision.** Background blockMesh `[-4, 6] x [-4, 4]` (chords), cubic cells `h0 = 0.25`,
slab `z in [0, h0]`; the `to_stl` surface (h = 1e-4 linear deflection) is mapped in z only
(`z in [0, w]` -> `[-h0, 2 h0]`, x-y unchanged) so it pierces both slab faces;
snappyHexMesh (surface level 3/4/5 for route levels 0/1/2, box level 2/2/3, no layers);
then `extrudeMesh` (one layer, thickness w) from the slab's back patch, `createPatch` to
`front`/`back` `empty`, `transformPoints` to `z in [0, w]`, `checkMesh`. Patch names
inlet/outlet/walls/body/front/back. Route B is meshed, not solved (optional per spec);
the case is still complete (U_inf = 1, slip walls, forceCoeffs with lRef 1, Aref w).
**Reason.** Template: OpenFOAM tutorial `incompressible/pimpleFoam/RAS/wingMotion`.
Stretching in z avoids STL faces coplanar with the slab boundaries.
**Evidence.** `runs/logs/l4/test_checkmesh_clean_route_a_and_b.json` (B levels 0-2: 2340,
2769, 5947 cells, 0 failed checks); `runs/logs/l4/test_route_b_extruded_geometry.json`
(mesh area = domain - aerofoil area, aerofoil area error 2.8e-5 relative).
**Owner.** L4

## L4-006 Cost
**Decision.** Finest level 35840 cells; nominal solves (levels 0/1/2 run concurrently):
solver execution 4.7 / 22.4 / 204.8 s, 355 / 414 / 846 iterations. Middle level alone is
~11 s solver time (~18 s wall including docker cp); the 9 smoothness solves took 104 s with
4 in parallel. classy_blocks import costs 35-50 s per fresh Python process on this machine
(trimesh/networkx import), which L5 workers will pay once each.
**Evidence.** `runs/logs/l4/test_route_a_monotone_convergence.json`,
`runs/logs/l4/test_cd_smoothness_in_radius.json`.
**Owner.** L4

## L4-007 Container restarts
**Decision.** `DockerRunner.copy_in` calls `ensure_running()` before every run: it starts
the container if it is stopped, re-creates it from the image if it was removed, and every
run recreates `/cases/<id>` from the host copy. No remote state is cached between runs (the
container copy is deleted after copy-out).
**Reason.** The host slept on 2026-11-29 02:40 (Kernel-Power), Docker Desktop's container
restarted on wake; an in-flight gate run was lost and one orphan `simpleFoam` of this
lane's own `routeA_L2` case kept running without a host driver. L4 killed that process tree
(by PID, after checking its cwd) and removed its case directory.
**Evidence.** `tests/l4_openfoam/test_gate_openfoam.py::test_runner_survives_container_restart`
(throwaway container: absent -> created, stopped -> restarted, `/cases` wiped -> recreated),
`runs/logs/l4/test_runner_survives_container_restart.json`.
**Owner.** L4

## Hypotheses, untested
* The low observed order of C_D convergence (0.58 over levels 0-2) may come from the
  `bounded` linearUpwind convection scheme or the corner cells of the O-grid; not
  investigated. Richardson value 5.5759 (0.06% below the reference).
  **Update (2026-12-01).** Both were tested after release in the CFD accuracy study
  (`docs/decisions/cfd-accuracy.md` CFD-004, `docs/studies/cfd-accuracy.md`): dropping
  `bounded` changes C_D by at most 1e-12, so it is ruled out; the convection scheme as such
  is ruled out too (the central-differencing and default solutions converge to a common
  limit). Level 3 raises the observed order to 0.829 (levels 1-3), so levels 0-2 are
  pre-asymptotic. The corner cells were not tested separately; the O-grid effect that was
  measured is the downstream grading (g_d = 1 shifts level-1 C_D by -0.006788).
* The quadratic-fit residual in the smoothness test (max 4.0e-6) may be dominated by the
  8-decimal vertex rounding of classy_blocks' blockMeshDict writer (1e-8 m in r times
  dC_D/dr = 129 per m is ~1.3e-6); not tested.
* The `openfoam.org` dictionaries (`foamRun`/`incompressibleFluid`, `momentumTransport`,
  `physicalProperties`) are written when `flavour="openfoam.org"` but have never been run.


<!-- merged from docs/decisions/L5.md -->

# L5 decisions

Lane L5 appends entries here (format of DECISIONS.md, numbered L5-001, L5-002, ...).
The conductor merges them into DECISIONS.md.

## L5-001 Sobol scrambling seed
**Decision.** `geomcap.uq.sampling.SOBOL_SEED = 1729`, replacing the Phase 0 placeholder 0. Sampler: `scipy.stats.qmc.Sobol(d, scramble=True, seed=1729)` (Owen scrambling, scipy 1.18.1). For `n` a power of two the first `n` points come from `random_base2(log2 n)`, so the 64-point study is exactly the first 64 rows of the 4096-point gate-1 draw. Points are mapped to theta by the inverse CDF of each marginal.
**Reason.** The seed had to be fixed before first use (spec rule 7). 1729 was chosen arbitrarily before any result was seen. It was never tuned against a gate.
**Evidence.** `tests/l5_uq/test_sampling.py::test_sobol_is_deterministic_and_seeded`, `::test_sobol_points_are_prefix_of_larger_draw`.
**Owner.** L5
**Correction (2026-12-01).** "Owen scrambling" above is wrong. scipy 1.18.1
`qmc.Sobol(scramble=True)` applies a left linear matrix scramble followed by a digital random
shift (LMS+shift, Matoušek 1998), as its docstring states ("If True, use LMS+shift
scrambling"); scipy's Halton sampler is the one that uses Owen scrambling. The sampler, the
seed and every point are unchanged; only the name was wrong. See also theory book ch. 7.2.

## L5-002 No ISO 2768 tables
**Decision.** `priors.py` builds priors only from explicit per-parameter tolerances that the caller passes (`sigma` for the normal and truncated normal, `tol` for the uniform). It embeds no ISO 2768 general-tolerance table or any other table, and has no tolerance-class API.
**Reason.** Spec Part A §5 L5 allows such a table only if every value is checked against a cited source and tested. No such source is available offline in this build, so the table is left out.
**Evidence.** `tests/l5_uq/test_priors.py::test_no_tolerance_tables_in_uq`.
**Owner.** L5

## L5-003 Sigma is the covariance of the truncated prior
**Decision.** `Prior.cov()` returns the covariance of the distribution actually sampled. For the 4-sigma truncated normal that is `sigma^2 v(4)`, with `v(k) = 1 - 2k phi(k)/(2 Phi(k) - 1)` = 0.998929 (scipy `truncnorm.var`). The first-order variance `g^T Sigma g` uses this Sigma, and gate 1 compares sample moments against it.
**Reason.** The MC estimate samples the truncated distribution, so the like-for-like first-order comparison uses the same second moments. The difference from the untruncated sigma^2 is 0.107 % in variance and 0.054 % in std, far below gate 3's 25 % tolerance. Either choice would therefore pass or fail gate 3 together, but the truncated value is the correct one.
**Evidence.** `tests/l5_uq/test_priors.py::test_truncated_variance_is_used_in_cov`.
**Owner.** L5

## L5-004 Bootstrap method
**Decision.** `mc_moments` uses the nonparametric bootstrap with B = `n_boot` = 2000 resamples (default) of size n, drawn with replacement by `numpy.random.default_rng(seed=0)`. The interval is the **percentile** interval at levels (1-ci)/2 and (1+ci)/2 (numpy linear quantiles), with ci = 0.95. The std is the ddof = 1 sample std, both as the point estimate and inside each resample.
**Reason.** This is the simplest standard interval and it is deterministic. At n = 64 the percentile CI of a std under-covers slightly. Measured coverage on iid normal data (n = 64, 400 replicates, B = 1000) is in `runs/logs/l5/test_bootstrap_std_ci_coverage_iid_normal.json`. Note that the 64 Sobol points are not iid, so the bootstrap CI is conservative for a QMC design, not exact.
**Owner.** L5

## L5-005 First-order estimator and per-parameter contributions
**Decision.** `first_order` evaluates J at theta_bar and theta_bar +/- h_i e_i (2d + 1 = 7 solves for d = 3). It computes `g_i = (J+ - J-)/(2 h_i)`, `Var = g^T Sigma g`, and contributions `g_i (Sigma g)_i`, which reduce to `g_i^2 Sigma_ii` for diagonal Sigma and sum to Var. As diagnostics only, it also returns the diagonal second differences `H_ii` and `J(theta_bar) + 0.5 sum H_ii Sigma_ii`. The 2d + 1 points are evaluated through a keyword-only `map_fn`, so the solver runs can go in a process pool. Theta_bar is the prior mean, which is the nominal theta because the prior is symmetric.
**Evidence.** `tests/l5_uq/test_moments.py`. For linear J, first-order mean and std are exact to 1e-8, and MC (n = 64 and 4096) brackets both inside its bootstrap CIs. For a quadratic in r, the first-order mean bias equals `c Var(r)` exactly, and the MC CI resolves it.
**Owner.** L5

## L5-006 Mesh size for the per-realisation Gmsh mesh
**Decision.** `UQ_MESH_H = 0.01` m (Gmsh MeshSizeMax) for the tet mesh of the fluid domain in each realisation. The STL linear deflection is h/10 = 0.001 m.
**Reason.** This mesh exists to prove that every realisation meshes (gate 2). The 64 solves use L4's Route A hex mesh at level 1, not this mesh. At the shape default h = 0.005 each fluid mesh is about 8x larger (an estimated ~6e5 tets), which adds disk use and run time on a shared machine without testing anything new. The cylinder face and patches are resolved at either size.
**Owner.** L5

## L5-007 FD step size: h_i = one prior sigma (cx 0.001, cy 0.001, r 0.0005 m)
**Decision.** `FD_STEPS = {cx: 0.001, cy: 0.001, r: 0.0005}` m, i.e. one sigma of the untruncated prior per parameter, at Route A level 1.
**Reason (r, from L4's data).** `runs/logs/l4/test_cd_smoothness_in_radius.json` holds 9 (r, C_D) points over r = 0.05 +/- 0.001 at level 1. A cubic fit gives J'' = 2636.7 /m^2 and J''' = 9.06e4 /m^3, with max residual 1.0e-7. So L4's quadratic-fit residual (max 3.98e-6) is mostly the cubic term, and the mesh/solver noise is at most about 1e-7. The central-FD gradient error is at most |J'''| h^2/6 + eps/h. With the conservative eps = 3.98e-6, the optimum is h_opt = (3 eps/|J'''|)^(1/3) = 5.09e-4 m, about sigma_r. At h = 5e-4 the truncation bound is 3.8e-3 and the noise bound 8.0e-3, against dC_D/dr = 129.12 /m: under 1e-4 relative. The FD gradient from L4's scan at h = 2.5e-4 / 5e-4 / 1e-3 is 129.1159 / 129.1184 / 129.1298, a spread under 1.1e-4 relative.
**Reason (cx, cy: targeted check, no L4 data).** I made no assumption here. I ran 13 extra level-1 solves: nominal, and +/- {0.5, 1, 2} sigma in each parameter (`runs/logs/l5/fd_step_check.json`, cases under `runs/uq/fd_check/`). Central-FD gradients at h = 0.5 / 1 / 2 sigma: cx -5.91207 / -5.91256 / -5.91400 /m (spread 3.7e-4 relative); cy 0.066630 / 0.066626 / 0.066465 /m (6e-5 relative between 0.5 and 1 sigma, 2.5e-3 at 2 sigma); r 129.11595 / 129.11841 / 129.12981 /m. The r values reproduce L4's scan exactly. The cy slope is small because cy = 0.2 m is 5 mm below the channel centreline 0.205 m, about which C_D is symmetric: the second difference in cy is about -13 /m^2, and 2 x (-6.6) x (0.2 - 0.205) = 0.066 matches. At h = sigma_cy, J+ - J- is about 1.3e-4, roughly 1000 times the ~1e-7 noise. h = sigma is therefore in the flat part of the error curve for all three parameters.
**Owner.** L5

## L5-008 Definition of "match the prior to 2 %" (gate 1)
**Decision.** Use n = 4096 points, `sobol_thetas(default_cylinder_prior, 4096)`, with target moments taken from the truncated prior. (a) Means: `|m_i - mu_i|/|mu_i| <= 0.02` (relative, as briefed). I also assert the much stricter `|m_i - mu_i|/sigma_i <= 0.02`, because the relative-to-mean form is vacuous when mu is about 0.2 m and sigma about 1 mm. (b) Standard deviations: `|s_i - sigma_i|/sigma_i <= 0.02`, ddof = 1. (c) Covariance: for i != j, `|C_ij - Sigma_ij|/(sigma_i sigma_j) <= 0.02`, i.e. a correlation error of at most 0.02 (Sigma_ij = 0). The diagonal is covered by (b).
**Evidence.** `runs/logs/l5/test_sampler_statistics_match_prior_4096.json`.
**Owner.** L5

## L5-009 Driver structure and failure log
**Decision.** `materialise` runs every requested step even after an earlier one fails, and records each step's status, error, traceback and wall time in `runs/uq/<id>/manifest.json`. The manifest is written as `"running"` before any work, so a hard crash leaves a visible trace. `materialise_all` returns one record per input, in input order. A worker crash (an exception escaping the worker, e.g. BrokenProcessPool) becomes a failed record. Each run writes `runs/uq/materialise_summary.json` and `materialise_failures.json` and appends every failure to `runs/uq/failures.jsonl`. The solve stage (`solve`, `solve_all`, `SolverObjective`) follows the same pattern, writing `solve.json` per id and `solve_summary.json` / `solve_failures.json`. Parallelism is `ProcessPoolExecutor` with the spawn context, capped at `MAX_WORKERS = 4` (more raises ValueError). `workers = 1` runs serially in-process.
**Import isolation.** CAD, meshing and OpenFOAM are reached only through Geometry methods and through `geomcap.discretize.volume.mesh_quality` / `openfoam.mesh_case` / `openfoam.run_case`, imported lazily inside step functions. The AST scan flags only the forbidden top-level packages, not `geomcap.*`, so no callable-injection layer was needed. `tests/contract/test_import_isolation.py` passes.
**Owner.** L5

## L5-010 One single-use process per realisation (after gate 2 attempt 1)
**Decision.** `_parallel_map` runs each job in its own 1-worker spawn `ProcessPoolExecutor`. At most `workers` (<= 4) such processes are alive at once, and parent threads only wait on them. Each worker writes `runs/uq/<id>/faulthandler.log` (native crash stack).
**Reason.** Gate 2 attempt 1 used one shared 4-worker pool. Jobs 0000-0003 succeeded. One worker running 0004-0006 then died abruptly in the `mesh` step: the surface mesh had been written, the volume job had not. That raised `BrokenProcessPool` for the whole pool, so 60 of 64 records were marked failed. They were recorded, not dropped, but 57 of them were never attempted and none could be attributed to a cause. With one process per job, a crash fails only the job that crashed.
**Evidence.** `runs/logs/l5/gate2_attempt1_test_all_64_realisations_build_export_mesh.json` (n_ok 4, n_failed 60, all `BrokenProcessPool`), `runs/logs/l5/gate2_attempt1_pytest.txt`, `runs/logs/l5/gate2_attempt1_materialise_summary.json`. Refuting checks: (1) `check_surface(read_mesh(...))` on all 7 cached surface meshes, including those of 0004-0006, repeated in one process: all watertight/manifold, exit 0. (2) Realisations 0004 and 0005 materialised serially in one process (step, stl, mesh): both ok, exit 0. So the crash is not deterministic per realisation, and a second mesh in the same process does not cause it. Test: `tests/l5_uq/test_driver.py::test_hard_crash_in_one_parallel_job_fails_only_that_job`.
**Owner.** L5

## L5-011 Gate 2 attempts 2 and 3
**Decision.** Attempt 2 (per-job processes, started 2026-11-28 23:09 local time) finished 62/64. Realisations 0058 and 0059 started their Gmsh volume jobs at 23:26. Gmsh logged 9628 s and 11639 s wall against under 1 s CPU ("Done optimizing mesh (Wall 9614.71s, CPU 0.2s)"), i.e. the processes were stalled by the machine's idle/sleep state (the conductor reports sleep from 02:40 on 11-29 to 07:55 on 11-30). Both meshes were written at 02:40. After resume, both worker processes spun at about 0.75 core each, with the working set pinned at 43 MB against 840 MB private, for more than 20 min with no progress in the manifest. I stopped those two processes (mine). The driver recorded them as crashed, and only them, which confirms L5-010. Attempt 3, with the machine awake, passed 64/64 in 620 s.
**Evidence.** `runs/logs/l5/gate2_attempt2_*.json|txt`. Gmsh reports in `runs/cache/cylinder_channel/657277d1a2b857ee/` and `becf17b87855a857/` (`*.msh.report.json`). Attempt 3: `runs/logs/l5/test_all_64_realisations_build_export_mesh.json`, `runs/logs/l5/gate2_pytest.txt`.
**Owner.** L5

## L5-012 Gate 3 result
**Decision/result.** All 64 Route A level-1 solves converged (0 failed, 420 s wall, 4 workers). MC C_D: mean 5.58932 (95 % CI 5.57405 to 5.60587), std 0.064361 (95 % CI 0.053125 to 0.073301); percentile bootstrap, B = 2000, seed 0. First order (7 solves): mean J(theta_bar) = 5.58880, std 0.064795, inside the MC std CI, 0.67 % from the MC std (gate: inside the CI or within 25 %). Variance contributions: r 4.163e-3 (99.17 %), cx 3.49e-5 (0.83 %), cy 4.4e-9 (1e-4 %). The second-order mean diagnostic, 5.58919, moves the first-order mean by 3.9e-4 toward the MC mean, which is far inside the MC mean CI. No investigation runs were needed.
**Evidence.** `runs/uq/summary.json`, `runs/logs/l5/test_first_order_std_within_mc_ci_or_25pct.json`, `runs/uq/solve_summary.json`, `runs/logs/l5/gate_pytest.txt`.
**Owner.** L5

## Hypotheses, untested
- The gate 2 attempt-1 worker death happened under concurrency: 4 workers, each holding JAX + OCP + trimesh/manifold3d in memory, plus their Gmsh subprocesses, on a shared 16 GB machine with other lanes running. Memory pressure or a native fault in `read_mesh`/`check_surface` under load may be the cause. Neither was isolated. If it recurs, `faulthandler.log` in the affected `runs/uq/<id>/` should show the stack.


<!-- merged from docs/decisions/L6.md -->

# L6 decisions

Lane L6 appends entries here (format of DECISIONS.md, numbered L6-001, L6-002, ...).
The conductor merges them into DECISIONS.md.

## L6-001 GLB layout: upper-cased custom attributes plus a float32 residual per field
**Decision.** `write_glb` writes glTF 2.0 binary by hand (numpy + json + struct; no new
dependency). Each field `name` becomes `_<NAME>`, with `NAME` = `name.upper()` and every
character outside `[A-Z0-9_]` replaced by `_` (glTF requires application attributes to
start with `_`; upper case follows the semantic-name convention and the frozen stub
docstring). A second float32 attribute `_<NAME>_LO` holds the rounding residual
`v - float32(v)`, so `hi + lo` restores the float64 value. Names that collide after
sanitising (e.g. `p` and `P`, or `a` and `a_lo`) raise `ValueError`. The original
case-preserving name, both attribute names, and min/max are listed in
`asset.extras.geomcap.fields`. `COLOR_0` is uint8-normalised RGBA of the first field
through a colormap defined in `viz/gltf.py` (`geomcap-blue-red`, 5 RGB stops, not a copy
of any published map, values treated as linear RGB). `asset.extras.geomcap.color_range =
[min, max]` of that field. POSITION is float32 (required by glTF) and has no coordinate
transform (geomcap axes, z = extrusion).
**Reason.** glTF 2.0 has no float64 accessor type. With float32 alone, a field such as
p ~ 1e5 Pa misses the 1e-6 gate: measured 3.8e-3 for p and 1.5e-5 for T ~ 300.
**Evidence.** `runs/logs/l6/test_glb_round_trip_trimesh_geometry_and_every_field_1e6.json`
(`field_max_abs_err_float32_only_trimesh` vs `field_max_abs_err_trimesh`, 1.2e-10 for p).
Limit: positions keep float32 rounding (7.4e-9 m measured at coordinates up to 0.25 m).
Since |x| <= 8 m keeps the half-ulp under 4.8e-7, the 1e-6 geometry gate holds for
geometries within about 8 m of the origin.
**Correction (2026-12-01).** The bound holds further out than stated. Per coordinate, float32
rounding of |x| in [2^k, 2^(k+1)) errs by at most 2^(k-24) m, which is below 1e-6 m for
k <= 4, i.e. for |x| < 32 m (2^-20, about 9.5e-7 m), and above it from 32 m on (2^-19, about
1.9e-6 m). The geometry gate therefore holds within 32 m of the origin; 8 m (bound 4.8e-7 m)
is a conservative statement of the same limit (theory book ch. VIII.1).
**Owner.** L6

## L6-002 trimesh reload: `process=False`; custom attributes do round-trip
**Decision.** The gate reloads with `trimesh.load(path, force="scene", process=False)`.
trimesh 5.2.2 keeps `_`-prefixed attributes in `Trimesh.vertex_attributes` as float32
`(N, 1)`, and COLOR_0 as `visual.vertex_attributes["color"]`. So the trimesh check needs
no own parser. `read_glb` parses JSON + BIN chunks itself anyway (contract function), and
the gate checks both paths.
**Reason.** With `process=True`, trimesh merges coincident vertices (a duplicated seam
column) and drops unreferenced ones, which changes N and misaligns fields.
**Evidence.** `tests/l6_viz/test_gltf.py::test_trimesh_process_true_merges_seam_vertices`.
Probe at build time: 6 coincident-pair vertices -> 4 with process=True, 6 with
process=False.
**Owner.** L6

## L6-003 Which vertices `write_glb` writes
**Decision.** Surface mesh (dim 2): all `mesh.points` in order, so fields stay aligned with
`mesh.points`. Triangles are written as they are, and quads are split `(0,1,2), (0,2,3)`.
Volume mesh (dim 3): only faces of `mesh.patches`, with vertices compacted in increasing
original index and fields sliced the same way (`surface_triangles()` returns the kept
indices).
**Owner.** L6

## L6-004 Vendored three.js for examples/viewer.html
**Decision.** three.js r170 = npm `three@0.170.0`, licence MIT (registry metadata, and
`examples/vendor/three.LICENSE` from the tarball: "Copyright 2010-2024 three.js authors").
Source: `https://registry.npmjs.org/three/-/three-0.170.0.tgz`, fetched at build time
(2026-11-28). Its sha512 matched the registry `dist.integrity`
`sha512-FQK+LEpYc0fBD+J8g6oSEyyNzjp+Q7Ks1C568WWaoMRLW+TkNNWmenWeGgJjV105Gd+p/2ql1ZcjYvNiPZBhuQ==`
(tarball sha256 `4a608a355dcaba72e0e5383cdc814303f5b6060b43c238cdf6932dceb699238d`).
Files copied unmodified (sha256):
`vendor/three.module.js` (build/three.module.js) ce1fa418de16a19495a9f72495580e3015d7745c296d3ce0485897f902ddedfb;
`vendor/jsm/loaders/GLTFLoader.js` 45139faddd5aaf48ed2d62203d976e5cbd703db1a592de40527f9f6cf58abd44;
`vendor/jsm/utils/BufferGeometryUtils.js` c25b7930e570e9ec56173cd3b866ec8d2e10016630db3937efb439daf1cedbf6;
`vendor/jsm/controls/OrbitControls.js` 80efaadea4f8a636a65fb0bd08bfef62f3d93a0bb94e2e7500f23176c5c07f4e;
`vendor/three.LICENSE` 4c40a1ef62450b857c3b2aaf294936304cd552d965fbcd9d32d4c5bcf4ba4454.
r170 was chosen because its `three.module.js` is self-contained (no `three.core.js`
split). The viewer uses an import map (`three` -> `./vendor/three.module.js`), so it needs
no build step. Browsers block ES modules on `file://`, so the page is served with
`uv run python -m http.server 8000 -d examples` and opened at
`viewer.html?glb=<path>` (or via the file picker or drag and drop). Tests never download
anything. `tests/l6_viz/test_viewer.py` checks that every import resolves to a local file.
**Reason.** Spec: three.js from a local file, no build step, no CDN.
**Note for conductor.** `LICENSES.md` covers Python packages only. The vendored MIT
JavaScript should get a line there (architect-owned file).
**Owner.** L6

## L6-005 bridges/cfdlab.py implementation
**Decision.** `mask` = `diff.indicator.chi(geometry.sdf(), grid, theta, eps)`.
`sdf_on_grid` = `geometry.sdf()(grid, theta)`. `boundary_velocity` = (`bp(theta)`,
`diff.velocity.normals`, `diff.velocity.explicit_velocity`). `shape_gradient` =
`sum_i w_i g_i (V_i . n_i)` with `V.n` from `normal_velocity_explicit` (route a) and
trapezoid chord weights `w_i = (|X_i - X_{i-1}| + |X_{i+1} - X_i|) / 2` of the closed
boundary polyline. `boundary_velocity` and `shape_gradient` use jitted kernels cached per
(geometry instance, n_points) (`functools.lru_cache`; geometry instances hash by
identity), because eager JAX took > 2 min for n = 2000 on this machine. `geometry=None`
uses one module-level `CylinderChannel()`. No solver, OCP, gmsh or foamlib import; the
contract import-isolation test covers `geomcap.bridges.cfdlab`.
**Evidence.** Circle, n = 2000: dA/dr - 2 pi r = -1.29e-7. This matches the chord-sum
prediction 2 pi r * pi^2/(6 n^2) = 1.29e-7 for r = 0.05. dA/dcx and dA/dcy are about 1e-17
(`runs/logs/l6/test_shape_gradient_g1_circle_dA_dtheta_2000_points.json`). Naca4
cross-check against `jax.grad(polygon_area)` of the SDF polygon: max abs difference 2.1e-5
at n = 2000 (|dA/dt| = 0.68) (`runs/logs/l6/test_shape_gradient_g1_naca4_matches_grad_polygon_area.json`).
**Owner.** L6

## L6-006 OpenFOAM wall-pressure export (gate 2)
**Decision.** `geomcap/viz/fields.py::patch_surface(points, faces, face_fields, ...)` is
pure numpy. It compacts a patch, keeps tri/quad faces, fan-triangulates larger polygons,
and moves face values to vertices by face-area-weighted averaging. The case is read on the
host with foamlib inside the test (`tests/l6_viz/test_foam_glb.py::read_patch_field`),
because `geomcap/viz` may not import foamlib. For a `zeroGradient` patch, which writes no
`value`, the face value is `internalField[owner[face]]`. That is how OpenFOAM evaluates
zeroGradient.
**Evidence.** The synthetic ASCII case passes (`runs/logs/l6/test_patch_reader_on_synthetic_ascii_case.json`).
On the L4 Route A level-1 case this test produced, the reader and export give 160 body
faces and 320 vertices. Field round-trip error is 1.7e-16 and geometry error 7.4e-9. Max p
is at x = 0.150 (stagnation, cx - r), and vertex radius error is 3.6e-9. The gate test
still fails on `run_case(...)["converged"] == False`: L4's result has
`residual_control_converged: true` but `cd_change_last_window: Infinity` after 165
iterations, shorter than the 200-iteration window. On the final gate run (L4 code changed
in between), the result was 365 iterations, residuals ~9e-13, C_D 5.588796,
`cd_change_last_window` 1.95e-6 > 1e-6, so `converged` was still False. This is
PENDING-DEPENDENCY on L4 (`runs/logs/l6/gate_pytest.txt`).
**Owner.** L6

## Hypotheses, untested
- three.js colour management may show COLOR_0 slightly lighter than the stop values,
  because glTF vertex colours are linear and the renderer outputs sRGB. No browser was
  run in this build; the viewer is checked statically only.


<!-- merged from docs/decisions/integration.md -->

# Integration decisions

Integration engineer (conductor's integration phase). Format of DECISIONS.md, numbered
INT-001, INT-002, .... The conductor merges them into DECISIONS.md.

## INT-001 `examples/run_pipeline.py` structure
**Decision.** Five stages (`cad`, `surface`, `volume`, `openfoam`, `glb`). Each one checks
its own output and raises on failure: STEP/STL non-empty; surface watertight and manifold
(`check_surface`); tet mesh with all six patches non-empty, no `_untagged` face and no
inverted tet (`mesh_quality`); `mesh_case` with 0 failed checkMesh checks; `run_case`
`converged`; GLB round trip within 1e-6. The manifest is rewritten after every stage, so a
failure leaves `status: failed`, `failed_stage` and the traceback in
`runs/pipeline/manifest.json`, and the process exits non-zero. Both meshes use
`h = CylinderChannel.default_h` (0.005 m) unless `--h` is given. STL linear deflection is
h/10, the same rule as L5. Meshes go to `runs/pipeline/` (explicit `out_path`), not to the
shared cache. `runs/pipeline/` is deleted and recreated at the start of each run, so the
manifest never lists stale files. With no OpenFOAM runner the script exits with the probe
log. `--skip-openfoam` records `openfoam` and `glb` as `skipped`, never as passed.
**Reason.** Spec §6 and the conductor's brief ("fail loudly").
**Evidence.** `runs/logs/integration/run_pipeline.txt`, `runs/pipeline/manifest.json`.
**Owner.** integration

## INT-002 OpenFOAM patch-field reader moved to `geomcap/discretize/foam_fields.py`
**Decision.** L6's host-side reader (`read_patch_field` and its helpers `_boundary_entries` and
`_latest_time_dir`) now lives in the new module `geomcap/discretize/foam_fields.py`. The
function bodies were moved verbatim, including the `assert`s that report malformed input, so
behaviour is unchanged. `tests/l6_viz/test_foam_glb.py` imports it from there. Its assertions
are unchanged; only the reader definitions and one docstring sentence about the reader's
location changed. `examples/run_pipeline.py` imports it the same way and passes the arrays to
`geomcap.viz.fields.patch_surface` and `geomcap.viz.gltf.write_glb`.
**Reason.** The reader uses foamlib, so it belongs inside the L4 foam boundary.
CONTRACT section 8 allows foamlib in `discretize/foam_*.py`, while `geomcap/viz` may not
import it. Authorised by the conductor. This replaces the first integration version, in which
the example loaded the test file by path and so depended on pytest.
**Evidence.** `runs/logs/integration/after_reader_move.txt` (`pytest
tests/l6_viz/test_foam_glb.py tests/contract -q`),
`runs/logs/integration/run_pipeline_after_reader_move.txt`,
`runs/logs/integration/ruff_after_reader_move.txt`.
**Owner.** integration (conductor-authorised; module inside L4's prefix)

## INT-003 `examples/run_uq.py` and `--reuse`
**Decision.** The default path runs the whole study through L5's API:
`default_study` -> `materialise_all(steps=DEFAULT_STEPS, h=UQ_MESH_H, level=UQ_LEVEL)` ->
`solve_all` -> `mc_moments(n_boot=2000, seed=0)` -> `first_order(SolverObjective, ...,
map_fn=spawn pool.map)`. That is the same call sequence and arguments as L5's gate-3 test.
Any materialise or solve failure aborts (exit 1). `summary.json` keeps L5's schema and
adds the FD evaluations, C_L samples, run timings and `comparison_with_l5_gate`.
`--reuse` reads `runs/uq/<id>/solve.json` and `runs/uq/fd/<theta_key>/solve.json`. A record
is accepted only if it has status ok, `converged`, Route A level 1, and a case theta equal
to the study theta to 1e-12 m. Otherwise the script aborts.
**Evidence.** Reuse run on L5's gate outputs: all 64 C_D values identical to
`runs/uq/summary_l5_gate.json` (max abs diff 0.0), with the same MC and first-order numbers.
Kept as `runs/uq/summary_reuse.json` and `runs/uq/cd_histogram_reuse.png`.
**Owner.** integration

## INT-004 matplotlib: no dependency change
**Decision.** No `examples` dependency group was added. matplotlib 3.11.2 is already in
`.venv` and in `uv.lock`, as a transitive dependency of pyvista 0.49.3 and vtk 9.6.2
(`uv tree --invert --package matplotlib`). `run_uq.py` imports it lazily with the `Agg`
backend.
**Reason.** The brief says to add it only if it is missing. If pyvista ever drops it, the
fix is `uv add --group examples matplotlib==3.11.2` (architect-owned files).
**Owner.** integration

## INT-005 Stray `__tracked_surface.stl`: cause and fix
**Decision.** `tetwild_from_surface` (L3, `geomcap/discretize/volume.py`; the conductor
authorised this fix only) now calls `pytetwild.tetrahedralize` inside
`tempfile.TemporaryDirectory()` + `contextlib.chdir(tmp)`. Inputs and outputs are in-memory
arrays, so the result does not depend on the cwd.
**Evidence (cause).** Experiment: `pytetwild.tetrahedralize` on a trimesh icosphere, run
with an empty scratch directory as cwd. The directory listing was `[]` before the call and
`['__tracked_surface.stl']` after. The compiled wrapper
`.venv/Lib/site-packages/pytetwild/PyfTetWildWrapper.pyd` contains the string
`_tracked_surface.stl` (appended to an empty output prefix, giving a cwd-relative path).
The Python sources of pytetwild do not contain it.
**Evidence (fix).** `runs/logs/integration/l3_gate5_after_fix.txt`: the gate-5 tests
re-run from the repo root, followed by a scan of the repo (excluding `.venv`) for
`*tracked_surface*`.
**Caveat.** `os.chdir` is process-wide. A thread doing cwd-relative file work during the
fTetWild call would see the temporary directory. geomcap's parallelism is process-based
(L5), so this does not occur in the current code.
**Owner.** integration (L3 file)

## INT-006 Integration run outcomes
**Pipeline** (`uv run python examples/run_pipeline.py`, exit 0, 1 min 54 s,
`runs/logs/integration/run_pipeline.txt`, `runs/pipeline/manifest.json`): Route A level 1,
C_D 5.588796356613, C_L 0.009622206456188, converged true, 414 iterations, C_D change over
the last window 3.57e-8, final residuals <= 8.6e-13. Mesh counts: solid surface 888 points
and 1772 triangles; fluid tets 405625 (Gmsh route, 110469 points, 0 inverted, min scaled
Jacobian 0.176, all six patches non-empty, no untagged face); OpenFOAM 8960 cells with 0
failed checkMesh checks; body GLB 320 vertices from 160 faces, round-trip error 7.4e-9
(geometry) and 1.7e-16 (p). The pipeline C_D equals L5's nominal first-order evaluation
to every printed digit (`runs/uq/summary_l5_gate.json`, `first_order.mean`).
**UQ** (`uv run python examples/run_uq.py`, full re-run, exit 0, 20 min 33 s,
`runs/logs/integration/run_uq.txt`, `runs/uq/summary.json`, `runs/uq/cd_histogram.png`):
materialise 64/64 ok (742 s), solves 64/64 converged (435 s), first-order 7 solves (50 s),
4 workers. MC mean 5.589317 (95 % CI 5.574054 to 5.605874), std 0.064361 (CI 0.053125 to
0.073301). First-order mean 5.588796, std 0.064795 (inside the MC std CI, 0.67 % from the MC
std). Variance fractions: r 0.9917, cx 0.0083, cy 1.1e-6.
**Comparison with L5's gate run.** All 64 per-sample C_D values, and the MC and
first-order mean and std, are bit-identical to `runs/uq/summary_l5_gate.json`
(`comparison_with_l5_gate` in `runs/uq/summary.json`: max abs diff 0.0, 64/64 identical).
The 71 solves were really re-run: `solve.json` start stamps run from 2026-11-30T17:02:14Z
to 17:09:57Z, whereas L5's gate solve of 0000 started at 16:34:56Z. Same Sobol seed, same
cases, and deterministic simpleFoam on identical meshes give identical output.
**Gate 5 after the INT-005 fix** (`runs/logs/integration/l3_gate5_after_fix.txt`): 4 passed
(619 s); 0 `*tracked_surface*` files in the repo outside `.venv` before and after.
**Lint/contract.** `uv run ruff check geomcap tests tools examples` clean;
`uv run pytest tests/contract -q` 51 passed (`runs/logs/integration/contract_pytest.txt`).
**Owner.** integration
