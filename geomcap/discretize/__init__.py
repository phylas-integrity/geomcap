"""Meshing (owner L3: surface.py, volume.py, gmsh_worker.py) and OpenFOAM coupling
(owner L4: openfoam.py).

Gmsh is used ONLY through the subprocess worker ``python -m
geomcap.discretize.gmsh_worker``; only gmsh_worker.py may ``import gmsh``. foamlib and
classy_blocks are imported ONLY by openfoam.py (and L4's ``foam_*.py`` helpers).
"""
