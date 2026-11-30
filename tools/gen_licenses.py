"""Generate LICENSES.md from installed package metadata (architect-owned tool).

Scope: the FULL transitive runtime closure of ``geomcap`` as recorded in ``uv.lock``
(dependencies of the ``geomcap`` package, recursively, all platforms), plus the ``dev``
dependency group and its closure in a separate table. Licence data come only from
``importlib.metadata`` of the current environment, in this order of precedence:

1. ``License-Expression`` (PEP 639 core metadata)       -> SPDX as written
2. ``License ::`` trove classifiers                     -> mapped to SPDX by CLASSIFIER_SPDX
3. ``License`` free-text field                          -> accepted only if it is exactly
   one of KNOWN_SPDX; otherwise recorded as text and flagged

A row is flagged "verify before shipping" when: nothing is declared; a classifier does not
pin the licence version (e.g. "BSD License"); several classifiers are present; the free
``License`` field is not an exact SPDX id; or the package is not installed on this platform
(so its metadata cannot be read here).

Run: ``uv run python tools/gen_licenses.py`` (writes LICENSES.md).
"""

from __future__ import annotations

import importlib.metadata as md
import re
import sys
import tomllib
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Classifier -> (SPDX id, pins_version). pins_version False => flag for verification.
CLASSIFIER_SPDX: dict[str, tuple[str, bool]] = {
    "MIT License": ("MIT", True),
    "MIT No Attribution License (MIT-0)": ("MIT-0", True),
    "BSD License": ("BSD-?", False),
    "Apache Software License": ("Apache-2.0?", False),
    "ISC License (ISCL)": ("ISC", True),
    "Python Software Foundation License": ("PSF-2.0", True),
    "Mozilla Public License 2.0 (MPL 2.0)": ("MPL-2.0", True),
    "GNU General Public License v2 (GPLv2)": ("GPL-2.0-only", True),
    "GNU General Public License v2 or later (GPLv2+)": ("GPL-2.0-or-later", True),
    "GNU General Public License v3 (GPLv3)": ("GPL-3.0-only", True),
    "GNU General Public License v3 or later (GPLv3+)": ("GPL-3.0-or-later", True),
    "GNU Lesser General Public License v2 (LGPLv2)": ("LGPL-2.0-only", True),
    "GNU Lesser General Public License v2 or later (LGPLv2+)": ("LGPL-2.0-or-later", True),
    "GNU Lesser General Public License v3 (LGPLv3)": ("LGPL-3.0-only", True),
    "GNU Lesser General Public License v3 or later (LGPLv3+)": ("LGPL-3.0-or-later", True),
    "GNU Library or Lesser General Public License (LGPL)": ("LGPL-?", False),
    "GNU General Public License (GPL)": ("GPL-?", False),
    "The Unlicense (Unlicense)": ("Unlicense", True),
    "Zope Public License": ("ZPL-?", False),
    "Historical Permission Notice and Disclaimer (HPND)": ("HPND", True),
    "Academic Free License (AFL)": ("AFL-?", False),
    "Eclipse Public License 2.0 (EPL-2.0)": ("EPL-2.0", True),
    "Boost Software License 1.0 (BSL-1.0)": ("BSL-1.0", True),
}
#: Exact SPDX identifiers accepted from the free ``License`` field without a flag.
KNOWN_SPDX = {
    "MIT", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "0BSD", "ISC", "PSF-2.0",
    "MPL-2.0", "Zlib", "Unlicense", "CC0-1.0", "BSL-1.0", "EPL-2.0",
    "GPL-2.0-only", "GPL-2.0-or-later", "GPL-3.0-only", "GPL-3.0-or-later",
    "LGPL-2.1-only", "LGPL-2.1-or-later", "LGPL-3.0-only", "LGPL-3.0-or-later",
}
SPDX_TOKEN = re.compile(r"^[A-Za-z0-9.+\-]+(\s+(AND|OR|WITH)\s+[A-Za-z0-9.+\-]+)*$")


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def lock_closure() -> tuple[list[str], list[str]]:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    pkgs = {_norm(p["name"]): p for p in lock["package"]}

    def deps(p: dict) -> list[str]:
        out = []
        for d in p.get("dependencies", []):
            n = _norm(d["name"])
            out.append(n)
            for extra in d.get("extra", []):  # requested extras of that dependency
                opt = pkgs.get(n, {}).get("optional-dependencies", {}).get(extra, [])
                out += [_norm(e["name"]) for e in opt]
        return out

    def closure(start: list[str]) -> set[str]:
        seen: set[str] = set()
        stack = list(start)
        while stack:
            n = stack.pop()
            if n in seen or n not in pkgs:
                continue
            seen.add(n)
            stack += deps(pkgs[n])
        return seen

    root = pkgs["geomcap"]
    runtime = closure(deps(root))
    dev_start = [_norm(d["name"]) for d in root.get("dev-dependencies", {}).get("dev", [])]
    dev = closure(dev_start) - runtime
    direct = set(deps(root)) | set(dev_start)
    return sorted(runtime), sorted(dev), direct, pkgs  # type: ignore[return-value]


def license_row(name: str, lock_version: str) -> dict[str, str]:
    try:
        dist = md.distribution(name)
    except md.PackageNotFoundError:
        return {"version": lock_version, "spdx": "?", "source": "not installed on this platform",
                "flag": "VERIFY", "note": f"in uv.lock for other platforms ({sys.platform} env)"}
    meta = dist.metadata
    expr = (meta.get("License-Expression") or "").strip()
    classifiers = [c.split("::", 1)[1].strip() for c in meta.get_all("Classifier") or []
                   if c.startswith("License ::")]
    classifiers = [c.split("::")[-1].strip() for c in classifiers]
    lic_field = (meta.get("License") or "").strip()
    notes: list[str] = []
    flag = ""
    if expr:
        spdx, source = expr, "License-Expression"
    elif classifiers:
        mapped = [CLASSIFIER_SPDX.get(c, (f"? ({c})", False)) for c in classifiers]
        spdx = " / ".join(m[0] for m in mapped)
        source = "License classifier"
        if len(mapped) > 1 or not all(m[1] for m in mapped):
            flag = "VERIFY"
            notes.append("classifier(s): " + "; ".join(classifiers))
        if lic_field and len(lic_field) < 60 and SPDX_TOKEN.match(lic_field):
            notes.append(f"License field: {lic_field}")
            family = mapped[0][0].split("-")[0]
            if (len(mapped) == 1 and not mapped[0][1] and lic_field in KNOWN_SPDX
                    and lic_field.startswith(family + "-")):
                spdx, flag = lic_field, ""
                notes.append("exact SPDX id in License field pins the classifier")
    elif lic_field:
        first = lic_field.splitlines()[0][:80]
        source = "License field"
        if lic_field in KNOWN_SPDX:
            spdx, flag = lic_field, ""
        else:
            spdx, flag = "?", "VERIFY"
            notes.append(f"License field text (not an exact SPDX id): {first!r}")
    else:
        spdx, source, flag = "?", "none", "VERIFY"
    return {"version": dist.version, "spdx": spdx, "source": source, "flag": flag,
            "note": "; ".join(notes)}


HEADER = """# LICENSES

Generated by `tools/gen_licenses.py` on {today} from `importlib.metadata` of the installed
environment (Python {py}, {plat}). Do not edit by hand; re-run the script.

Scope: the full transitive runtime closure of `geomcap` from `uv.lock` ({n_rt} packages),
then the `dev` group closure ({n_dev} additional packages). **Direct** dependencies are
marked with `*`. A licence id here is what the package *declares in its metadata*; it is
not a legal review. Rows flagged **VERIFY** must be checked against the upstream licence
text before shipping. `?` in an id means the metadata does not pin it (e.g. the classifier
"BSD License" does not say which BSD variant).

## Copyleft components and module boundaries

* **Gmsh** declares `{gmsh}` in its metadata. The project brief describes Gmsh as
  GPL-2.0-or-later with an exception; the metadata does not encode any exception, so the
  exact terms are VERIFY (read the licence text shipped by Gmsh). Gmsh is used only through the
  subprocess worker `python -m geomcap.discretize.gmsh_worker`, which exchanges files;
  `import gmsh` appears in no other module (enforced by
  `tests/contract/test_import_isolation.py::test_only_gmsh_worker_imports_gmsh`).
* **foamlib** declares `{foamlib}`. OpenFOAM itself is GPL software that is not a Python
  dependency here; it runs in a separate container/VM through the runner interface.
  foamlib and classy_blocks are imported only by `geomcap/discretize/openfoam.py` (and
  L4's `discretize/foam_*.py`), enforced by
  `test_only_openfoam_module_imports_foamlib`.
* `geomcap/diff/` and `geomcap/uq/` import none of OCP, build123d, gmsh, foamlib (contract
  tests, static and runtime).
* Binary wheels bundle native libraries that their package metadata does not describe
  separately. For example `cadquery-ocp` declares `{ocp}`, but its wheel ships the Open
  CASCADE Technology libraries, whose own licence is not stated in that metadata; `vtk`,
  `embreex`, `llvmlite` and others also bundle native code. VERIFY the bundled
  third-party notices before shipping binaries.
"""


def main() -> int:
    runtime, dev, direct, pkgs = lock_closure()
    rows = {n: license_row(n, pkgs[n].get("version", "?")) for n in runtime + dev}

    def table(names: list[str]) -> list[str]:
        out = ["| package | version | SPDX (declared) | source of claim | verify before "
               "shipping | note |", "|---|---|---|---|---|---|"]
        for n in names:
            r = rows[n]
            star = "*" if n in direct else ""
            out.append(f"| {n}{star} | {r['version']} | {r['spdx']} | {r['source']} | "
                       f"{r['flag']} | {r['note'].replace('|', '/')} |")
        return out

    def g(name: str) -> str:
        return rows.get(name, {}).get("spdx", "?")

    text = HEADER.format(
        today=date.today().isoformat(), py=sys.version.split()[0], plat=sys.platform,
        n_rt=len(runtime), n_dev=len(dev), gmsh=g("gmsh"), foamlib=g("foamlib"),
        ocp=g("cadquery-ocp"),
    )
    n_flag = sum(1 for r in rows.values() if r["flag"])
    lines = [text, f"Flagged for verification: {n_flag} of {len(rows)} rows.", "",
             "## Runtime dependencies", "", *table(runtime), "",
             "## Development dependencies (not shipped)", "", *table(dev), ""]
    (ROOT / "LICENSES.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote LICENSES.md: {len(runtime)} runtime + {len(dev)} dev rows, {n_flag} flagged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
