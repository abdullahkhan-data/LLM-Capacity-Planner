# Contributing

Thanks for helping. This project is valued for being correct, so every change to the math needs
a derivation and a test.

## Setup

```bash
uv sync --all-extras      # Python 3.12+, installs dev tools and the API extra
uv run pre-commit install # optional: run the same checks on commit
make check                # ruff, ruff format --check, mypy --strict, pytest with the 90% coverage gate
```

The calculator has no build step. Run `make site` and open http://127.0.0.1:8000/site/.

## Changing the model math

1. Change the Python function in `src/capacity_planner/`.
2. Add or update a golden test. Derive the expected value in a comment, so a reviewer can check it
   with a calculator. If the formula comes from a paper, engine docs or a datasheet, cite it.
3. Port the change to `site/planner.js`, keeping the same order of operations.
4. `make vectors` regenerates `site/vectors.json`. Then run `make parity` (Node) or open
   `/tests_js/parity.html` from `make site`.
5. Update `docs/methodology.md` and, if an assumption changed, the assumption register.

## Adding a model or GPU

- Models go in `src/capacity_planner/data/models.json`. Copy only the relevant `config.json`
  fields verbatim and add the `source_url`. Add the model to `PLAN_CASES` in `vectors.py`.
- GPUs go in `data/gpus.json`. Use **dense** tensor-core peaks (halve 2:4 sparsity figures), cite
  the datasheet, and note anything derived.
- Run `make vectors` afterwards.

## Ground rules

- Never commit measurements you did not take, or present estimates as measurements. Synthetic
  data must say it is synthetic.
- Prices are always user input. Catalog prices are labelled examples.
- No confidential data in issues, examples or tests: no internal hostnames, model paths, tokens,
  or customer or employer information.
- Keep commits focused, and use the PR template checklist.
