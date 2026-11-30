# 0005: Hand-ported JavaScript checked by generated parity vectors

## Context

The calculator must run as static files on GitHub Pages: no server, no build step, and usable
offline once loaded. The Python package is the source of truth. The options were:

1. Pyodide, which ships about 10 MB of runtime and starts slowly on phones.
2. Transpiling Python to JS, which is brittle with dataclasses and typing.
3. Porting the math by hand and proving the two versions are equivalent.

## Decision

Option 3. `site/planner.js` mirrors the Python functions one by one and keeps the order of
floating-point operations. `python -m capacity_planner.vectors` exports inputs and Python outputs
(numbers, commands, YAML, warnings and fleet recommendations) to `site/vectors.json`.
`tests_js/parity.mjs` compares the two under Node in CI and before every Pages deploy, and the
browser page `tests_js/parity.html` runs the same check locally. Numbers must agree to a relative
tolerance of 1e-9 and strings must match exactly. A pytest check fails when the vectors are stale.

## Consequences

The calculator ships about 60 KB of JavaScript and stays in step with Python. Every change to the
math touches two files, and the parity check blocks any merge that updates only one of them. The
vectors cover every bundled model, every quantization scheme, both deployment platforms and the
fleet ranking.
