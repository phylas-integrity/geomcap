"""Static checks of examples/viewer.html: local three.js only, no CDN, no build step."""

from __future__ import annotations

import json
import re
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
VIEWER = EXAMPLES / "viewer.html"
VENDOR = EXAMPLES / "vendor"

EXPECTED_MODULES = {
    "three.module.js",
    "GLTFLoader.js",
    "OrbitControls.js",
    "BufferGeometryUtils.js",
}

_IMPORT_STMT = re.compile(
    r"""(?m)^\s*(?:import\b[^;'"]*?\bfrom\s*|import\s*|\}\s*from\s*)['"]([^'"]+)['"]""")


def _imports(js: str) -> list[str]:
    """Specifiers of static import statements (not strings or comments)."""
    return _IMPORT_STMT.findall(js)


def test_viewer_uses_only_local_three(l6_log):
    html = VIEWER.read_text(encoding="utf-8")
    importmap = json.loads(
        re.search(r'<script type="importmap">(.*?)</script>', html, re.S).group(1))["imports"]
    assert importmap["three"] == "./vendor/three.module.js"
    assert not re.search(r"""src\s*=\s*['"]https?:""", html)
    assert not re.search(r"""(?:import|from)\s*['"]https?:""", html)
    assert all(not v.startswith(("http:", "https:", "//")) for v in importmap.values())

    # resolve every module the page and the vendored addons import
    missing, seen = [], []
    todo = [(VIEWER, s) for s in _imports(html.split('<script type="module">', 1)[1])]
    while todo:
        src, spec = todo.pop()
        if spec == "three":
            target = (EXAMPLES / importmap["three"]).resolve()
        elif spec.startswith("three/addons/"):
            target = (EXAMPLES / importmap["three/addons/"] / spec[len("three/addons/"):]).resolve()
        elif spec.startswith("."):
            target = (src.parent / spec).resolve()
        else:
            missing.append(f"{src.name}: unresolvable specifier {spec!r}")
            continue
        if target in seen:
            continue
        seen.append(target)
        if not target.is_file():
            missing.append(f"{src.name}: {spec} -> {target}")
            continue
        if target.name != "three.module.js":
            todo += [(target, s) for s in _imports(target.read_text(encoding="utf-8"))]
    names = {p.name for p in seen}
    ok = not missing and names == EXPECTED_MODULES
    l6_log("test_viewer_uses_only_local_three", {
        "resolved_modules": [p.relative_to(EXAMPLES).as_posix() for p in seen],
        "expected": sorted(EXPECTED_MODULES), "missing": missing, "pass": ok})
    assert not missing, missing
    assert names == EXPECTED_MODULES
    assert (VENDOR / "three.LICENSE").is_file()
