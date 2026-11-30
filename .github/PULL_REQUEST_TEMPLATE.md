## Summary

<!-- What does this change and why? Link the issue if there is one. -->

## Evidence

<!-- Tests added or changed, and the measured numbers they produce (absolute values, with the
tolerance). For OpenFOAM-dependent changes, say whether you ran the `openfoam` tests and on
which backend. -->

## Checklist

- [ ] Tests cover the change, and `uv run pytest -m "not openfoam"` passes locally.
- [ ] If the change touches meshing, OpenFOAM or UQ, I ran the `openfoam` tests (Docker backend) or say here why not.
- [ ] No acceptance gate is weakened: no tolerance loosened, no test deleted, skipped, xfailed or mocked to make it pass (see `docs/validation.md`).
- [ ] Every judgement call or deviation is recorded in `DECISIONS.md` (or the relevant `docs/decisions/` file) with reason and evidence.
- [ ] Module boundaries hold: `tests/contract/test_import_isolation.py` passes, and no copyleft import moved outside its boundary module.
- [ ] `uv run ruff check geomcap tests tools examples` is clean.
- [ ] `uv.lock` is updated if dependencies changed (`uv lock --check` passes), and `LICENSES.md` is regenerated.
- [ ] `CHANGELOG.md` has an entry under "Unreleased" for user-visible changes.
