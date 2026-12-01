"""Solver-free tests of the study-only options (CFD accuracy study,
``docs/decisions/cfd-accuracy.md``): extended Route A levels, block-spec overrides,
``grad_scheme``, and ``docker_runner`` for a second image. The defaults must stay those
of the v0.1.0 gates.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from geomcap.discretize import foam_blocks, foam_runner, openfoam
from geomcap.shapes import CylinderChannel


def _foam(path):
    from foamlib import FoamFile

    return FoamFile(path)


def _hex_counts(block_mesh_dict: str) -> list[tuple[int, int, int]]:
    return [tuple(int(v) for v in m.groups())
            for m in re.finditer(r"hex\s*\([^)]*\)\s*\(\s*(\d+)\s+(\d+)\s+(\d+)\s*\)",
                                 block_mesh_dict)]


def test_gate_levels_unchanged():
    assert foam_blocks.LEVELS == (0, 1, 2)
    for k in (0, 1, 2):
        s = foam_blocks.level_spec(k)
        b = foam_blocks.BASE
        assert (s.n_c, s.n_r, s.n_d) == (b.n_c * 2**k, b.n_r * 2**k, b.n_d * 2**k)
        assert (s.g_r, s.g_d) == (6.0, 5.0)
    assert [foam_blocks.n_cells(k) for k in (0, 1, 2)] == [2240, 8960, 35840]


def test_extended_levels_double_every_count():
    assert [foam_blocks.n_cells(k) for k in foam_blocks.EXTENDED_LEVELS] == [
        2240, 8960, 35840, 143360, 573440]
    for k in (1, 2, 3, 4):
        a, b = foam_blocks.level_spec(k - 1), foam_blocks.level_spec(k)
        assert (b.n_c, b.n_r, b.n_d) == (2 * a.n_c, 2 * a.n_r, 2 * a.n_d)
        assert (b.g_r, b.g_d) == (a.g_r, a.g_d)
    with pytest.raises(ValueError):
        foam_blocks.level_spec(5)


def test_level_spec_overrides():
    s = foam_blocks.level_spec(1, g_r=1.0, n_d=160)
    assert (s.n_c, s.n_r, s.n_d, s.g_r, s.g_d) == (40, 36, 160, 1.0, 5.0)
    assert foam_blocks.n_cells(1, s) == 4 * 40 * 36 + 160 * 40
    with pytest.raises(ValueError):
        foam_blocks.level_spec(1, n_x=3)


@pytest.fixture(scope="module")
def study_cases(tmp_path_factory):
    root = tmp_path_factory.mktemp("study_opts")
    g = CylinderChannel()
    return {
        "default": openfoam.write_case(g, root / "default", level=1),
        "spec": openfoam.write_case(g, root / "spec", level=1,
                                    block_spec={"n_d": 160, "g_r": 3.0},
                                    grad_scheme=("leastSquares",)),
        "L3": openfoam.write_case(g, root / "L3", level=3),
    }


def test_block_spec_option_writes_counts_and_meta(study_cases):
    text = (study_cases["spec"] / "system" / "blockMeshDict").read_text(encoding="utf-8")
    counts = _hex_counts(text)
    assert len(counts) == 5
    assert sorted(c[0] * c[1] for c in counts) == sorted([40 * 36] * 4 + [160 * 40])
    meta = openfoam.foam_case.read_meta(study_cases["spec"])
    assert meta["block_spec"] == {"n_d": 160, "g_r": 3.0}
    assert meta["n_cells_expected"] == 4 * 40 * 36 + 160 * 40
    u = np.asarray(_foam(study_cases["spec"] / "0" / "U")["boundaryField"]["inlet"]["value"])
    assert u.shape == (40, 3)


def test_level3_case_counts(study_cases):
    text = (study_cases["L3"] / "system" / "blockMeshDict").read_text(encoding="utf-8")
    assert sum(a * b * c for a, b, c in _hex_counts(text)) == 143360
    assert openfoam.foam_case.read_meta(study_cases["L3"])["n_cells_expected"] == 143360


def test_default_schemes_unchanged(study_cases):
    fs = _foam(study_cases["default"] / "system" / "fvSchemes")
    assert list(fs["gradSchemes"]["default"]) == ["Gauss", "linear"]
    assert list(fs["divSchemes"]["div(phi,U)"]) == ["bounded", "Gauss", "linearUpwind",
                                                    "grad(U)"]
    assert "block_spec" not in openfoam.foam_case.read_meta(study_cases["default"])
    fs2 = _foam(study_cases["spec"] / "system" / "fvSchemes")
    assert fs2["gradSchemes"]["default"] == "leastSquares"


def test_docker_runner_refuses_default_container():
    with pytest.raises(ValueError):
        foam_runner.docker_runner("some/image:tag", foam_runner.DEFAULT_CONTAINER)


def test_docker_runner_without_docker_returns_none(monkeypatch):
    monkeypatch.setattr(foam_runner.shutil, "which", lambda _name: None)
    assert foam_runner.docker_runner("openfoam/openfoam12-paraview510", "geomcap-foam-org") \
        is None
    assert any("docker" in m for m in foam_runner.probe_log())
    assert openfoam.docker_runner is foam_runner.docker_runner


def test_exec_argv_env_script_and_user():
    a = foam_runner._exec_argv("c1", "echo hi")
    assert a == ["docker", "exec", "c1", "bash", "-lc", "echo hi"]
    b = foam_runner._exec_argv("c2", "echo hi", "/opt/openfoam11/etc/bashrc", "root")
    assert b[:5] == ["docker", "exec", "-u", "root", "c2"]
    assert b[-1] == "source /opt/openfoam11/etc/bashrc >/dev/null 2>&1; echo hi"


def test_org_flavour_dictionaries(tmp_path):
    """openfoam.org (checked against OpenFOAM-11, docs/decisions/cfd-accuracy.md): quoted
    library names, foamRun, forceCoeffs.dat in the extension loop; .com unchanged."""
    g = CylinderChannel()
    org = openfoam.write_case(g, tmp_path / "org", level=0, flavour="openfoam.org")
    com = openfoam.write_case(g, tmp_path / "com", level=0)
    cd_org = (org / "system" / "controlDict").read_text(encoding="utf-8")
    cd_com = (com / "system" / "controlDict").read_text(encoding="utf-8")
    assert 'libs ("libforces.so");' in cd_org and "libs (forces);" in cd_com
    assert "foamRun" in cd_org and "incompressibleFluid" in cd_org
    assert "forceCoeffs.dat" in (org / "Allsolve").read_text(encoding="utf-8")
    assert "coefficient.dat" in (com / "Allsolve").read_text(encoding="utf-8")
    assert (org / "constant" / "physicalProperties").exists()
    assert (org / "constant" / "momentumTransport").exists()


def test_read_force_coeffs_org_file_name(tmp_path):
    from geomcap.discretize import foam_parse

    d = tmp_path / "postProcessing" / "forceCoeffs" / "0"
    d.mkdir(parents=True)
    (d / "forceCoeffs.dat").write_text("# Time Cm Cd Cl Cl(f) Cl(r)\n1 0.1 5.5 0.01 0 0\n"
                                       "2 0.1 5.6 0.02 0 0\n", encoding="utf-8")
    c = foam_parse.read_force_coeffs(tmp_path)
    np.testing.assert_allclose(c["Cd"], [5.5, 5.6])
    np.testing.assert_allclose(c["Cl"], [0.01, 0.02])


def test_parse_solver_log_org_time_lines():
    from geomcap.discretize import foam_parse

    body = ("smoothSolver:  Solving for Ux, Initial residual = 1e-3, Final residual = 1e-5, "
            "No Iterations 2\nGAMG:  Solving for p, Initial residual = 2e-3, Final residual "
            "= 1e-5, No Iterations 3\n")
    org = "".join(f"Time = {i}s\n\n{body}" for i in (1, 2, 3))
    com = "".join(f"Time = {i}\n\n{body}" for i in (1, 2, 3))
    for text in (org, com):
        r = foam_parse.parse_solver_log(text)
        assert r["iterations"] == 3
        assert r["final_residuals"] == {"Ux": 1e-3, "p": 2e-3}
