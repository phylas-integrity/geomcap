"""Hand-authored pipeline diagram for the README -> docs/assets/img/pipeline.svg.

The SVG is written verbatim (no plotting library): text stays as <text>, it sits on a white
panel so it reads on GitHub's light and dark themes, and the file is a few KB. The only
numbers in it are the headline validation values, copied from REPORT.md §1 and §3.
"""

from __future__ import annotations

from _vis import IMG, rel

FONT = 'system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif'
MONO = 'ui-monospace, "SFMono-Regular", Consolas, "Liberation Mono", monospace'

SVG = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="600" viewBox="0 0 1000 600" role="img" aria-labelledby="title desc">
  <title id="title">geomcap pipeline</title>
  <desc id="desc">Shape parameters theta feed three branches. Top: exact B-rep with build123d and OCCT, exported as STEP and STL, meshed by a Gmsh worker into surface and tet meshes with tagged patches (pytetwild fallback), and written as GLB with per-vertex fields. Middle: OpenFOAM, Route A a classy_blocks O-grid built from theta, Route B snappyHexMesh from the STL; the solves give C_D and C_L, and 64 Sobol realisations compare Monte Carlo with the first-order estimate. Bottom: a differentiable SDF, mask chi and boundary velocity in JAX, exposed by bridges/cfdlab.py to JAX solvers.</desc>
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#6b7280"/>
    </marker>
    <marker id="arrg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#00987a"/>
    </marker>
    <style>
      .panel {{ fill: #ffffff; stroke: #d0d7de; stroke-width: 1; }}
      .theta {{ fill: #f3f0fd; stroke: #6a4ce2; stroke-width: 1.6; }}
      .cad   {{ fill: #eef5fd; stroke: #257de0; stroke-width: 1.5; }}
      .foam  {{ fill: #fef3ec; stroke: #f47230; stroke-width: 1.5; }}
      .sub   {{ fill: #ffffff; stroke: #f47230; stroke-width: 1.1; }}
      .uq    {{ fill: #fef3ec; stroke: #f47230; stroke-width: 1.5; }}
      .diff  {{ fill: #e8f8f3; stroke: #00b894; stroke-width: 1.5; }}
      .ext   {{ fill: #f6f7f9; stroke: #00b894; stroke-width: 1.4; stroke-dasharray: 6 4; }}
      .flow  {{ fill: none; stroke: #6b7280; stroke-width: 1.6; }}
      .gflow {{ fill: none; stroke: #00987a; stroke-width: 1.6; stroke-dasharray: 6 4; }}
      .h   {{ font: 600 15px {FONT}; fill: #1f2328; }}
      .big {{ font: 600 30px {FONT}; fill: #4b33b8; }}
      .t   {{ font: 400 12.5px {FONT}; fill: #3d444d; }}
      .m   {{ font: 500 11.5px {MONO}; fill: #1757ac; }}
      .mo  {{ font: 500 11.5px {MONO}; fill: #b4501c; }}
      .mg  {{ font: 500 11.5px {MONO}; fill: #00795f; }}
      .lbl {{ font: italic 500 11.5px {FONT}; fill: #59636e; }}
      .glbl {{ font: italic 500 11.5px {FONT}; fill: #00795f; }}
      .foot {{ font: 400 12px {FONT}; fill: #59636e; }}
    </style>
  </defs>

  <rect class="panel" x="0.5" y="0.5" width="999" height="599" rx="14"/>

  <!-- theta: one tall box feeding the three rows -->
  <rect class="theta" x="24" y="40" width="142" height="470" rx="10"/>
  <text class="big" x="95" y="250" text-anchor="middle">θ</text>
  <text class="h" x="95" y="278" text-anchor="middle">shape</text>
  <text class="h" x="95" y="296" text-anchor="middle">parameters</text>
  <text class="t" x="95" y="326" text-anchor="middle">CylinderChannel</text>
  <text class="m" x="95" y="343" text-anchor="middle">(cx, cy, r)</text>
  <text class="t" x="95" y="368" text-anchor="middle">Naca4</text>
  <text class="m" x="95" y="385" text-anchor="middle">(m, p, t, α)</text>

  <!-- row 1: exact geometry -> meshes -> GLB -->
  <rect class="cad" x="214" y="40" width="226" height="104" rx="10"/>
  <text class="h" x="327" y="68" text-anchor="middle">Exact B-rep</text>
  <text class="t" x="327" y="89" text-anchor="middle">build123d / OCCT solids</text>
  <text class="t" x="327" y="107" text-anchor="middle">fluid domain, healing</text>
  <text class="m" x="327" y="130" text-anchor="middle">STEP · BREP · STL</text>

  <rect class="cad" x="486" y="40" width="250" height="104" rx="10"/>
  <text class="h" x="611" y="68" text-anchor="middle">Meshes</text>
  <text class="t" x="611" y="89" text-anchor="middle">Gmsh worker (subprocess)</text>
  <text class="t" x="611" y="107" text-anchor="middle">surface + tet, tagged patches</text>
  <text class="m" x="611" y="130" text-anchor="middle">pytetwild fallback</text>

  <rect class="cad" x="782" y="40" width="194" height="104" rx="10"/>
  <text class="h" x="879" y="68" text-anchor="middle">GLB</text>
  <text class="t" x="879" y="89" text-anchor="middle">per-vertex fields</text>
  <text class="t" x="879" y="107" text-anchor="middle">(float32 + residual)</text>
  <text class="m" x="879" y="130" text-anchor="middle">three.js viewer</text>

  <path class="flow" d="M166,92 H210" marker-end="url(#arr)"/>
  <path class="flow" d="M440,92 H482" marker-end="url(#arr)"/>
  <text class="lbl" x="461" y="84" text-anchor="middle">STEP</text>
  <path class="flow" d="M736,78 H778" marker-end="url(#arr)"/>
  <text class="lbl" x="757" y="70" text-anchor="middle">mesh</text>

  <!-- row 2: OpenFOAM with two routes -> UQ -->
  <rect class="foam" x="486" y="186" width="250" height="210" rx="10"/>
  <text class="h" x="611" y="212" text-anchor="middle">OpenFOAM case</text>
  <text class="t" x="611" y="231" text-anchor="middle">foamlib · Docker / WSL runner</text>

  <rect class="sub" x="502" y="244" width="218" height="58" rx="7"/>
  <text class="h" x="611" y="267" text-anchor="middle" style="font-size:13.5px">Route B</text>
  <text class="t" x="611" y="288" text-anchor="middle">snappyHexMesh from STL</text>

  <rect class="sub" x="502" y="314" width="218" height="58" rx="7"/>
  <text class="h" x="611" y="337" text-anchor="middle" style="font-size:13.5px">Route A</text>
  <text class="t" x="611" y="358" text-anchor="middle">classy_blocks O-grid from θ</text>
  <text class="mo" x="611" y="388" text-anchor="middle">steady solve → C_D, C_L</text>

  <path class="flow" d="M327,144 V273 H498" marker-end="url(#arr)"/>
  <text class="lbl" x="335" y="200">STL</text>
  <path class="flow" d="M166,343 H498" marker-end="url(#arr)"/>
  <text class="lbl" x="190" y="334">same topology for every θ</text>

  <path class="flow" d="M736,214 H758 V114 H778" marker-end="url(#arr)"/>
  <text class="lbl" x="771" y="168" transform="rotate(-90 771 168)" text-anchor="middle">wall p</text>

  <rect class="uq" x="782" y="236" width="194" height="140" rx="10"/>
  <text class="h" x="879" y="262" text-anchor="middle">Shape UQ</text>
  <text class="t" x="879" y="284" text-anchor="middle">64 Sobol realisations</text>
  <text class="t" x="879" y="302" text-anchor="middle">each: θᵢ → B-rep → solve</text>
  <text class="t" x="879" y="324" text-anchor="middle">Monte Carlo vs</text>
  <text class="t" x="879" y="342" text-anchor="middle">first-order (7 solves)</text>
  <text class="mo" x="879" y="364" text-anchor="middle">mean, std of C_D</text>
  <path class="flow" d="M736,306 H778" marker-end="url(#arr)"/>
  <text class="lbl" x="757" y="298" text-anchor="middle">C_D</text>

  <!-- row 3: differentiable branch -> bridge -> JAX solvers -->
  <rect class="diff" x="214" y="418" width="226" height="92" rx="10"/>
  <text class="h" x="327" y="444" text-anchor="middle">Differentiable geometry</text>
  <text class="t" x="327" y="464" text-anchor="middle">SDF φ, mask χ, boundary</text>
  <text class="t" x="327" y="481" text-anchor="middle">velocity ∂X/∂θ</text>
  <text class="mg" x="327" y="499" text-anchor="middle">pure JAX · jit · grad · vmap</text>

  <rect class="diff" x="486" y="418" width="250" height="92" rx="10"/>
  <text class="h" x="611" y="444" text-anchor="middle">bridges/cfdlab.py</text>
  <text class="mg" x="611" y="465" text-anchor="middle">mask · sdf_on_grid</text>
  <text class="mg" x="611" y="482" text-anchor="middle">boundary_velocity</text>
  <text class="mg" x="611" y="499" text-anchor="middle">shape_gradient</text>

  <rect class="ext" x="782" y="418" width="194" height="92" rx="10"/>
  <text class="h" x="879" y="444" text-anchor="middle">JAX solvers</text>
  <text class="t" x="879" y="464" text-anchor="middle">Brinkman / level set</text>
  <text class="t" x="879" y="482" text-anchor="middle">adjoint dJ/dθ</text>
  <text class="glbl" x="879" y="499" text-anchor="middle">external, not bundled</text>

  <path class="flow" d="M166,464 H210" marker-end="url(#arr)"/>
  <path class="flow" d="M440,464 H482" marker-end="url(#arr)"/>
  <path class="gflow" d="M736,464 H778" marker-end="url(#arrg)"/>
  <text class="glbl" x="757" y="456" text-anchor="middle">arrays</text>

  <!-- footer -->
  <text class="foot" x="500" y="548" text-anchor="middle">DFG 2D-1 cylinder, Route A finest level: C_D 5.584499 vs reference 5.5795 (0.090 %)</text>
  <text class="foot" x="500" y="568" text-anchor="middle">UQ: Monte Carlo std 0.064361, first-order std 0.064795 (inside the MC 95 % CI); numbers from REPORT.md</text>
</svg>
"""


def main() -> list[str]:
    IMG.mkdir(parents=True, exist_ok=True)
    out = IMG / "pipeline.svg"
    out.write_text(SVG, encoding="utf-8", newline="\n")
    return [rel(out)]


if __name__ == "__main__":
    print(main())
