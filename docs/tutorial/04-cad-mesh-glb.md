# 4. CAD, meshes and GLB

The same parameter vector drives an exact boundary representation, tagged meshes and a file
a browser can open. This tutorial builds the cylinder channel at its nominal size, checks the
B-rep against closed-form volumes, meshes it with Gmsh, and writes a GLB with a per-vertex
field. It needs the CAD and meshing dependencies (`uv sync --locked` installs them) but no
OpenFOAM.

```python
import tempfile
from pathlib import Path

import numpy as np

import geomcap
from geomcap.cad import io as cad_io
from geomcap.shapes import CylinderChannel

geo = CylinderChannel()
out = Path(tempfile.mkdtemp(prefix="geomcap_tutorial_"))

solid, fluid = geo.brep(), geo.fluid_brep()
w, r = geo.w, float(geo.theta[2])
print(f"cylinder volume {solid.volume:.6e} m^3, exact {np.pi * r**2 * w:.6e} m^3")
print(f"fluid volume    {fluid.volume:.6e} m^3, exact {(2.2 * 0.41 - np.pi * r**2) * w:.6e} m^3")
assert abs(solid.volume - np.pi * r**2 * w) < 1e-12
assert abs(fluid.volume - (2.2 * 0.41 - np.pi * r**2) * w) < 1e-12

step = geo.to_step(out / "cylinder.step")
back = cad_io.read_step(step)
print("STEP round trip volume:", f"{back.volume:.6e}", "m^3")
```

Output:

```text
cylinder volume 7.853982e-05 m^3, exact 7.853982e-05 m^3
fluid volume    8.941460e-03 m^3, exact 8.941460e-03 m^3
STEP round trip volume: 7.853982e-05 m^3
```

The channel is extruded by `w = 0.01` m in z, so a 2D flow can be run as a one-cell-thick 3D
case. Now the surface mesh of the fluid domain. Gmsh runs in an isolated subprocess and the
boundary faces are tagged by geometric rules, so every face lands on a named patch.

```python
mesh = geo.surface_mesh(0.02, domain="fluid")
print("points:", mesh.n_points, " cells:", mesh.n_cells)
for name in mesh.patch_names():
    print(f"  patch {name:7s} {mesh.n_faces(name):5d} faces")
assert set(mesh.patch_names()) == {"back", "front", "inlet", "outlet", "walls", "body"}
```

Output:

```text
points: 5892  cells: 11784
  patch inlet      84 faces
  patch outlet     84 faces
  patch walls     880 faces
  patch body       64 faces
  patch front    5336 faces
  patch back     5336 faces
```

Finally a GLB, the format the [3D demo](../demos/3d.md) loads. Any per-vertex array can ride
along; here the distance of each vertex from the cylinder axis.

```python
from geomcap.viz import gltf

pts = mesh.points
dist = np.hypot(pts[:, 0] - geo.theta[0], pts[:, 1] - geo.theta[1])
glb = gltf.write_glb(mesh, out / "fluid.glb", fields={"axis_distance": dist})
verts, tris, fields = gltf.read_glb(glb)
print("GLB:", glb.stat().st_size, "bytes;", len(verts), "vertices;", sorted(fields))
assert np.allclose(fields["axis_distance"], dist, rtol=0, atol=1e-6)
```

Output:

```text
GLB: 284608 bytes; 5892 vertices; ['axis_distance']
```

Float64 values are stored as float32 pairs, so the field round-trips to better than `1e-6`
here; the [precision chapter](https://phylas-integrity.github.io/geomcap/theory/p8_exchange/01_gltf_precision.html)
explains how. From here `geo.to_openfoam(case_dir)` writes a solver case (see the
[OpenFOAM backend](../openfoam-backend.md)).
