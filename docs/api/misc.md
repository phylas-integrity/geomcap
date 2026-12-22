# Top level

Top-level package and process-pool helpers.

## `geomcap`

geomcap: parametric CAD to analysis-ready geometry with shape-parameter uncertainty.

Importing this package enables JAX float64 and nothing else. It must stay light: it must
NOT import OCP, build123d, gmsh, foamlib (or cadquery). Heavy back-ends are imported
lazily inside the functions that need them. See `docs/CONTRACT.md`.

Source: [`geomcap/__init__.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/__init__.py)

## `geomcap.parallel`

Machine-wide cap on concurrent heavy workers (docs/validation.md §3.4: <= 4; verifier N5.4).

`GEOMCAP_MAX_WORKERS` is the TOTAL budget of concurrent heavy workers (meshing or solver
processes) for everything geomcap runs at once; default `4`, never more than
`HARD_CAP`. Under pytest-xdist the budget is split evenly over the xdist workers
(`PYTEST_XDIST_WORKER_COUNT`, set by xdist in each worker), so `pytest -n 3` gives
each worker `4 // 3 = 1` and the run as a whole never exceeds the budget. Outside xdist
a single process gets the whole budget.

Stdlib only: imported by `geomcap.uq` (which must stay free of heavy back-ends) and by
the L4/L5 tests.

Source: [`geomcap/parallel.py`](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/parallel.py)

### `total_budget`

```python
total_budget() -> int
```

Total concurrent heavy workers allowed across all processes (1..HARD_CAP).

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/parallel.py#L36)

### `max_workers`

```python
max_workers() -> int
```

Heavy workers THIS process may run at once: the total budget divided over the
pytest-xdist workers (if any), at least 1.

[source](https://github.com/phylas-integrity/geomcap/blob/main/geomcap/parallel.py#L43)
