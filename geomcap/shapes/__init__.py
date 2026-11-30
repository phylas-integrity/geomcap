"""Reference shapes (architect-owned). Importable without OCP/gmsh/foamlib."""

from geomcap.shapes.cylinder_channel import CylinderChannel
from geomcap.shapes.naca4 import Naca4, naca4_points

__all__ = ["CylinderChannel", "Naca4", "naca4_points"]
