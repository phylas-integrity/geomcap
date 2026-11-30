# Security policy

## Supported versions

geomcap is pre-1.0 research software. Only the latest release on `main` receives fixes.

| Version | Supported |
|---|---|
| 0.1.x | yes |

## Reporting a vulnerability

Please do not open a public issue for a security problem. Report it privately through
GitHub's private vulnerability reporting: open the repository's **Security** tab and choose
**Report a vulnerability**. Include the affected version or commit, a description, and a
minimal reproduction if you have one.

We aim to acknowledge a report within 7 days and to agree a fix and disclosure timeline with
you after that.

## Scope notes

geomcap reads and writes files and starts subprocesses. These are the places most likely to
matter:

- **CAD import.** STEP, IGES and BREP files are parsed by Open CASCADE (through OCP). Treat
  CAD files from untrusted sources as untrusted input.
- **Gmsh worker.** `python -m geomcap.discretize.gmsh_worker` reads a JSON job file and the
  STEP file it names, and writes a mesh file. It is started with `sys.executable`; no shell is
  involved.
- **OpenFOAM runner.** The Docker backend runs OpenFOAM commands inside a container with
  `docker exec ... bash -lc`, copying case directories in and out with `docker cp` (no bind
  mount). geomcap never pulls an image itself. The default image reference is pinned by
  digest, and the runner rejects a local image or container that does not match it.
  `GEOMCAP_FOAM_IMAGE` overrides the reference; if you override it, pin it by digest too.
- **Viewer.** `examples/viewer.html` is a static page with vendored three.js. Serve it only on
  localhost (`python -m http.server` binds to all interfaces by default; pass `--bind
  127.0.0.1` if you are on a shared network).

Vulnerabilities in dependencies (OCP/OCCT, Gmsh, OpenFOAM, JAX and others) should be reported
upstream. Tell us as well if geomcap's pinned version is affected, so we can update the lock.
