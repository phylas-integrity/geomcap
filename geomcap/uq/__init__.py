"""Shape-parameter uncertainty.

Must never import OCP, build123d, cadquery, gmsh or foamlib, directly or at import time
(contract test enforces). Heavy work goes through Geometry methods, which import lane
modules lazily.
"""
