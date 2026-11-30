## What and why

<!-- One paragraph. Link the issue if there is one. -->

## Checklist

- [ ] `make check` passes (ruff, format, mypy --strict, pytest with the coverage gate)
- [ ] New or changed math has a golden test with the derivation in a comment, and a citation if it comes from a paper, datasheet or engine docs
- [ ] If `site/planner.js` or any planner function changed: `make vectors` was run and the parity check passes (`node tests_js/parity.mjs` or `tests_js/parity.html`)
- [ ] If manifests changed: snapshots updated deliberately (`UPDATE_SNAPSHOTS=1 uv run pytest tests/test_deploy.py`) and the diff reviewed
- [ ] `docs/methodology.md` and `CHANGELOG.md` updated when behaviour changes
- [ ] No measurements, prices or benchmark numbers are presented without a source
