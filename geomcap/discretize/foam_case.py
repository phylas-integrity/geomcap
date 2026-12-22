"""OpenFOAM case dictionaries written with foamlib (owner: L4).

Steady, laminar, incompressible: ``simpleFoam`` with ``simulationType laminar`` on the
openfoam.com flavour (v2512 verified). Every file is written with LF line endings
(foamlib writes bytes; scripts are written with ``newline="\\n"``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from geomcap.shapes.cylinder_channel import D_REF, NU, U_MEAN, inlet_velocity

HEADER_VERSION = 2.0
CD_WINDOW = 200            # iterations over which the C_D change is measured
RESIDUAL_TOL = 1e-6        # spec: residuals below 1e-6 ...
CD_CHANGE_TOL = 1e-6       # ... and C_D change below 1e-6 over the last 200 iterations
MAX_EXTEND_CHUNKS = 20      # phase-2 cap: 20 x 200 iterations after residualControl

# default stopping tolerance for simpleFoam's residualControl (strictly below the spec
# threshold, so a case stopped by residualControl satisfies the residual criterion).
DEFAULT_RESIDUAL_CONTROL = 1e-8
DEFAULT_U_RELAX = 0.9
DEFAULT_N_NON_ORTH = 2   # level 2 stalls/diverges with 0 (see docs/decisions/L4.md)
DEFAULT_MAX_ITER = {0: 4000, 1: 8000, 2: 16000}


def _write(path: Path, entries: dict, cls: str = "dictionary", obj: str | None = None,
           location: str | None = None) -> Path:
    from foamlib import FoamFile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    header = {"version": HEADER_VERSION, "format": "ascii", "class": cls,
              "object": obj or path.name}
    if location:
        header["location"] = f"\"{location}\""
    f = FoamFile(path)
    with f:
        f["FoamFile"] = header
        for k, v in entries.items():
            f[k] = v
    return path


def write_text_lf(path: Path, text: str) -> Path:
    """Write ``text`` as UTF-8 with LF line endings, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return path


def force_function_objects(w: float, cofr, patches=("body",), *, mag_u: float = U_MEAN,
                           l_ref: float = D_REF, flavour: str = "openfoam.com") -> dict:
    """``forceCoeffs`` (route A: spec values magUInf 0.2, lRef 0.1, Aref 0.1 w) plus raw
    ``forces`` (for the coefficient-definition check)."""
    common = {
        # openfoam.org reads libs as a list of file names (quoted strings)
        "libs": ['"libforces.so"'] if flavour == "openfoam.org" else ["forces"],
        "patches": list(patches),
        "rho": "rhoInf",
        "rhoInf": 1.0,
        "CofR": [float(cofr[0]), float(cofr[1]), 0.0],
        "writeControl": "timeStep",
        "writeInterval": 1,
        "log": False,
    }
    return {
        "forceCoeffs": {
            "type": "forceCoeffs",
            **common,
            "liftDir": [0.0, 1.0, 0.0],
            "dragDir": [1.0, 0.0, 0.0],
            "pitchAxis": [0.0, 0.0, 1.0],
            "magUInf": float(mag_u),    # route A: 0.2
            "lRef": float(l_ref),       # route A: 0.1
            "Aref": float(l_ref) * w,   # route A: 0.1 * w
        },
        "forces": {"type": "forces", **common},
    }


def write_system(case_dir: Path, *, w: float, cofr, max_iter: int,
                 residual_control: float = DEFAULT_RESIDUAL_CONTROL,
                 div_scheme: tuple = ("bounded", "Gauss", "linearUpwind", "grad(U)"),
                 grad_scheme: tuple = ("Gauss", "linear"),
                 flavour: str = "openfoam.com", patches=("body",), mag_u: float = U_MEAN,
                 l_ref: float = D_REF, u_relax: float = DEFAULT_U_RELAX,
                 n_non_orth: int = DEFAULT_N_NON_ORTH) -> None:
    """Write ``system/`` (controlDict, fvSchemes, fvSolution, force coefficients).

    ``w`` is the case depth, ``cofr`` the centre of rotation, ``max_iter`` the SIMPLE
    iteration cap; the remaining keywords set schemes, relaxation and reference values.
    """
    case_dir = Path(case_dir)
    control = {
        "startFrom": "latestTime",
        "startTime": 0,
        "stopAt": "endTime",
        "endTime": int(max_iter),
        "deltaT": 1,
        "writeControl": "timeStep",
        "writeInterval": int(max_iter),
        "purgeWrite": 0,
        "writeFormat": "ascii",
        "writePrecision": 12,
        "writeCompression": False,
        "timeFormat": "general",
        "timePrecision": 8,
        "runTimeModifiable": False,
        "functions": force_function_objects(w, cofr, patches, mag_u=mag_u, l_ref=l_ref,
                                            flavour=flavour),
    }
    if flavour == "openfoam.org":  # untested: no openfoam.org install available
        control = {"application": "foamRun", "solver": "incompressibleFluid", **control}
    else:
        control = {"application": "simpleFoam", **control}
    _write(case_dir / "system" / "controlDict", control, obj="controlDict", location="system")
    _write(case_dir / "system" / "fvSchemes", {
        "ddtSchemes": {"default": "steadyState"},
        "gradSchemes": {"default": (grad_scheme[0] if len(grad_scheme) == 1
                                    else tuple(grad_scheme))},
        "divSchemes": {
            "default": "none",
            "div(phi,U)": tuple(div_scheme),
            "div((nuEff*dev2(T(grad(U)))))": ("Gauss", "linear"),
        },
        "laplacianSchemes": {"default": ("Gauss", "linear", "corrected")},
        "interpolationSchemes": {"default": "linear"},
        "snGradSchemes": {"default": "corrected"},
    }, obj="fvSchemes", location="system")
    _write(case_dir / "system" / "fvSolution", {
        "solvers": {
            "p": {"solver": "GAMG", "smoother": "GaussSeidel", "tolerance": 1e-12,
                  "relTol": 0.01},
            "U": {"solver": "smoothSolver", "smoother": "symGaussSeidel",
                  "tolerance": 1e-12, "relTol": 0.01},
        },
        "SIMPLE": {
            "nNonOrthogonalCorrectors": int(n_non_orth),
            "consistent": True,
            "residualControl": {"p": residual_control, "U": residual_control},
        },
        "relaxationFactors": {"equations": {"U": float(u_relax)}},
    }, obj="fvSolution", location="system")


def write_constant(case_dir: Path, flavour: str = "openfoam.com") -> None:
    """Write ``constant/`` (transport and turbulence properties) for the given ``flavour``."""
    case_dir = Path(case_dir)
    from foamlib import Dimensioned, DimensionSet

    nu = Dimensioned(NU, DimensionSet(length=2, time=-1), "nu")
    _write(case_dir / "constant" / "transportProperties",
           {"transportModel": "Newtonian", "nu": nu}, obj="transportProperties",
           location="constant")
    _write(case_dir / "constant" / "turbulenceProperties", {"simulationType": "laminar"},
           obj="turbulenceProperties", location="constant")
    if flavour == "openfoam.org":  # untested: no openfoam.org install available
        _write(case_dir / "constant" / "momentumTransport", {"simulationType": "laminar"},
               obj="momentumTransport", location="constant")
        _write(case_dir / "constant" / "physicalProperties",
               {"viscosityModel": "constant", "nu": nu}, obj="physicalProperties",
               location="constant")


def inlet_values(y: np.ndarray) -> np.ndarray:
    """(n, 3) inlet velocity vectors at face-centre heights ``y``."""
    u = np.zeros((len(y), 3))
    u[:, 0] = inlet_velocity(np.asarray(y, dtype=np.float64))
    return u


def write_fields(case_dir: Path, inlet_y: np.ndarray | None, *, front_back: str = "empty",
                 walls: str = "noSlip", u_inf: float = 1.0) -> None:
    """``0/U`` and ``0/p``. Inlet: ``nonuniform List<vector>`` of the channel profile at
    ``inlet_y`` (route A), or ``uniform (u_inf 0 0)`` when ``inlet_y`` is None (route B)."""
    from foamlib import DimensionSet

    case_dir = Path(case_dir)
    fb = {"type": front_back}
    _write(case_dir / "0" / "U", {
        "dimensions": DimensionSet(length=1, time=-1),
        "internalField": np.zeros(3),
        "boundaryField": {
            "inlet": {"type": "fixedValue",
                      "value": (np.array([u_inf, 0.0, 0.0]) if inlet_y is None
                                else inlet_values(inlet_y))},
            "outlet": {"type": "zeroGradient"},
            "walls": {"type": walls},
            "body": {"type": "noSlip"},
            "front": dict(fb),
            "back": dict(fb),
        },
    }, cls="volVectorField", obj="U", location="0")
    _write(case_dir / "0" / "p", {
        "dimensions": DimensionSet(length=2, time=-2),
        "internalField": 0.0,
        "boundaryField": {
            "inlet": {"type": "zeroGradient"},
            "outlet": {"type": "fixedValue", "value": 0.0},
            "walls": {"type": "zeroGradient"},
            "body": {"type": "zeroGradient"},
            "front": dict(fb),
            "back": dict(fb),
        },
    }, cls="volScalarField", obj="p", location="0")


def rewrite_inlet(case_dir: Path, inlet_y: np.ndarray) -> None:
    """Replace the inlet ``value`` list of ``0/U`` (after the real mesh exists)."""
    from foamlib import FoamFieldFile

    f = FoamFieldFile(Path(case_dir) / "0" / "U")
    with f:
        f["boundaryField"]["inlet"]["value"] = inlet_values(inlet_y)


def write_meta(case_dir: Path, meta: dict) -> Path:
    """Write ``geomcap_case.json`` (case provenance) into ``case_dir``."""
    return write_text_lf(Path(case_dir) / "geomcap_case.json",
                         json.dumps(meta, indent=2, sort_keys=True) + "\n")


def read_meta(case_dir: Path) -> dict:
    """Read ``geomcap_case.json`` from ``case_dir``."""
    return json.loads((Path(case_dir) / "geomcap_case.json").read_text(encoding="utf-8"))
