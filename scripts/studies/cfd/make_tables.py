"""Print the Markdown tables of docs/studies/cfd-accuracy.md from the study JSONs.

    uv run python scripts/studies/cfd/make_tables.py > runs/studies/cfd/tables.md
"""
from __future__ import annotations

import json

from common import REF_CD, STUDY


def _load(name):
    p = STUDY / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def f6(x):
    return "—" if x is None else f"{x:.6f}"


def refinement():
    d = _load("refinement.json")
    if d is None:
        return
    print("| Level | Cells | C_D | C_L | Iterations | Solver CPU (s) | Solve wall (s) |")
    print("|---|---|---|---|---|---|---|")
    for r in d["levels"]:
        print(f"| {r['level']} | {r['n_cells']} | {r['C_D']:.6f} | {r['C_L']:.6f} | "
              f"{r['iterations']} | {r['solver_execution_time_s']:.1f} | "
              f"{r['solve_wall_time_s']:.0f} |")
    print()
    print("| Levels | Observed order p | Richardson C_D | Richardson − ref | GCI fine "
          "(Fs 1.25) | Asymptotic ratio |")
    print("|---|---|---|---|---|---|")
    for t in d["triplets_C_D"]:
        lv = "-".join(map(str, t["levels"]))
        if t["p"] is None:
            print(f"| {lv} | none ({t['note']}) | — | — | — | — |")
            continue
        print(f"| {lv} | {t['p']:.3f} | {t['richardson']:.6f} | "
              f"{t['richardson'] - REF_CD:+.6f} | {100 * t['gci_fine_rel']:.4f}% "
              f"(±{t['gci_fine_abs']:.6f}) | {t['asymptotic_ratio']:.4f} |")
    print()
    print("C_L triplets:", [(t["levels"], None if t["p"] is None else round(t["p"], 3),
                            None if t["richardson"] is None else round(t["richardson"], 6))
                           for t in d["triplets_C_L"]])
    print()


def diagnosis():
    d = _load("diagnosis.json")
    if d is None:
        return
    a0 = d["a0_block_counts"]
    print(f"a0: all in-plane counts doubled: {a0['all_doubled']}; gradings identical: "
          f"{a0['all_grading_same']}; levels {list(a0['per_level'])}")
    print()
    print("| Family | C_D L0 | C_D L1 | C_D L2 | p (L0-2) | Richardson |")
    print("|---|---|---|---|---|---|")
    for k, v in d["families"].items():
        if v is None:
            continue
        t = v["triplet_C_D"]
        p = "—" if t["p"] is None else f"{t['p']:.3f}"
        print(f"| {k} | " + " | ".join(f"{c:.6f}" for c in v["C_D"]) +
              f" | {p} | {f6(t['richardson'])} |")
    print()
    for k, v in (d.get("families_L123") or {}).items():
        if v is None:
            continue
        t = v["triplet_C_D"]
        print(f"L1-3 {k}: C_D {[round(c, 6) for c in v['C_D']]} p "
              f"{None if t['p'] is None else round(t['p'], 3)} Richardson "
              f"{f6(t['richardson'])}")
    print()
    print("| Variant | C_D | C_L | Iterations | Final residuals (max) | C_D change, last "
          "200 |")
    print("|---|---|---|---|---|---|")
    for k, v in d["single"].items():
        print(f"| {k} | {v['C_D']:.6f} | {v['C_L']:.6f} | {v['iterations']} | "
              f"{max(v['final_residuals'].values()):.1e} | {v['cd_change_last_window']:.1e} |")
    print()


def org():
    d = _load("org.json")
    if d is None:
        return
    print(f"org: {d['image']} {d['digest']} OpenFOAM {d['version']}: C_D "
          f"{d['org']['C_D']:.9f} vs {d['com']['C_D']:.9f} (delta {d['delta_C_D']:.2e}, rel "
          f"{d['rel_delta_C_D']:.2e}); it {d['org']['iterations']} vs "
          f"{d['com']['iterations']}; converged {d['org']['converged']}")
    print()


def route_b():
    d = _load("route_b.json")
    if d is None:
        return
    print("| Level | Cells | C_D | C_L | Iterations | Converged | checkMesh failed |")
    print("|---|---|---|---|---|---|---|")
    for r in d["levels"]:
        print(f"| {r['level']} | {r['n_cells']} | {r['C_D']:.6f} | {r['C_L']:.6f} | "
              f"{r['iterations']} | {r['converged']} | {r['checkmesh_failed']} |")
    print()


def slivers():
    d = _load("slivers.json")
    if d is None:
        return
    print("| Mesh | h (m) | Variant | Tets | Min SJ | p1 SJ | Median SJ | SJ < 1e-3 | "
          "Wall (s) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in sorted(d["rows"], key=lambda r: (r["shape"], -r["h"], r["variant"])):
        print(f"| {r['shape']} {r['domain']} | {r['h']:g} | {r['variant']} | {r['n_tets']} | "
              f"{r['min_sj']:.2e} | {r['p01_sj']:.3f} | {r['median_sj']:.3f} | "
              f"{r['n_sj_below_1e-3']} | {r['wall_time_s']:.0f} |")
    print()


if __name__ == "__main__":
    for f in (refinement, diagnosis, org, route_b, slivers):
        f()
