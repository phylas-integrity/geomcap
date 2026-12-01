"""Study 4: run the openfoam.org dictionary variant (``flavour="openfoam.org"``) of the
nominal Route A level-1 case in an official openfoam.org image, and compare C_D with
the openfoam.com v2512 result (``refine_L1``).

    uv run python scripts/studies/cfd/run_org.py                     # org.json

Image: Docker Hub ``openfoam/openfoam11-paraview510:11``, the newest openfoam.org image on
Docker Hub when this was run (no openfoam12/13 repository exists under ``openfoam/``).
"""
from __future__ import annotations

from common import RESULTS, STUDY, load_valid, rel, solve, write_json

IMAGE_TAG = "openfoam/openfoam11-paraview510:11"
IMAGE_DIGEST = "sha256:fd10956e0b1eb70f9808baf2857e4baf846a0f6f272f73b6d00546eae96be181"
CONTAINER = "geomcap-foam-org"
ENV_SCRIPT = "/opt/openfoam11/etc/bashrc"


def main() -> dict:
    from geomcap.discretize import foam_runner

    runner = foam_runner.docker_runner(f"{IMAGE_TAG}@{IMAGE_DIGEST}", CONTAINER,
                                       env_script=ENV_SCRIPT, user="root")
    if runner is None:
        raise SystemExit(f"no runner: {foam_runner.probe_log()}")
    print(runner, flush=True)
    org = solve("org_L1", 1, runner=runner, flavour="openfoam.org", max_iter=8000,
                attempts=1)
    com = load_valid(RESULTS / "refine_L1.json")
    out = {"image": IMAGE_TAG, "digest": IMAGE_DIGEST, "image_id": runner.image_id,
           "version": runner.version, "flavour": runner.flavour,
           "org": {k: org[k] for k in ("C_D", "C_L", "iterations", "converged",
                                       "final_residuals", "cd_change_last_window",
                                       "solver_execution_time_s", "n_cells")},
           "com": None if com is None else {k: com[k] for k in ("C_D", "C_L", "iterations",
                                                                "converged", "version")},
           "sources": [rel(RESULTS / "org_L1.json"), rel(RESULTS / "refine_L1.json")]}
    if com is not None:
        out["delta_C_D"] = org["C_D"] - com["C_D"]
        out["rel_delta_C_D"] = out["delta_C_D"] / com["C_D"]
        out["delta_C_L"] = org["C_L"] - com["C_L"]
    write_json(STUDY / "org.json", out)
    return out


if __name__ == "__main__":
    print(main())
