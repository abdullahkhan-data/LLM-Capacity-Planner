# Architecture

```mermaid
flowchart LR
    subgraph Inputs
        CFG["HF config.json<br/>(bundled, local file, hf:org/name)"]
        CAT["GPU catalog<br/>data/gpus.json"]
        RES["guidellm / aiperf<br/>results"]
        TRF["Traffic profile + SLO"]
    end

    subgraph Core["capacity_planner (pure Python, no I/O)"]
        MOD["models.py<br/>spec + parameter count"]
        QNT["quant.py<br/>bits/weight, KV dtype"]
        MEM["memory.py<br/>weights, KV, vLLM pool"]
        PRF["perf.py<br/>roofline + concurrency"]
        SLO["slo.py<br/>max SLO-safe concurrency"]
        FLT["fleet.py<br/>replicas, ranking"]
        CAL["calibrate.py<br/>readers + MFU/MBU fit"]
        DEP["deploy.py + yamlgen.py<br/>vLLM args, K8s YAML"]
        PLN["planner.py<br/>plan() facade"]
    end

    subgraph Interfaces
        CLI["capplan CLI<br/>tables or --json"]
        API["FastAPI service<br/>OpenAPI /docs"]
        LIB["Python API<br/>from capacity_planner import plan"]
        JS["site/planner.js<br/>static calculator"]
    end

    CFG --> MOD
    CAT --> MEM
    QNT --> MEM
    MOD --> MEM --> PRF --> SLO --> FLT
    TRF --> FLT
    RES --> CAL --> PRF
    SLO --> PLN
    MEM --> PLN
    PLN --> DEP
    PLN --> CLI & API & LIB
    FLT --> CLI & API
    Core -. "vectors.py exports site/vectors.json" .-> JS
```

## Layers

| Layer | Modules | Rules |
|---|---|---|
| Data | `data/models.json`, `data/gpus.json` | Every value has a source URL. Datasheet values are dense peaks. |
| Math core | `models`, `quant`, `memory`, `perf`, `slo`, `fleet`, `calibrate` | Pure functions over frozen dataclasses. No network, no globals beyond the loaded catalogs. Every formula is in `docs/methodology.md`. |
| Artifacts | `deploy`, `yamlgen` | Deterministic output, snapshot-tested, mirrored in JS. |
| Facade | `planner.plan()`, `report` | The one call most users need, plus JSON-ready dictionaries with a `schema_version`. |
| Interfaces | `cli`, `server`, `site/` | Thin: parse input, call the facade, render. |

## The JavaScript port

The calculator runs entirely in the browser with no build step. `site/planner.js` is a manual port
of the math core and artifact generator that keeps the same operation order. Drift is caught by
**parity vectors** (see ADR 0005):

1. `python -m capacity_planner.vectors` writes `site/vectors.json` (inputs plus Python outputs for
   21 plans, 3 manifests, 3 config parses and 2 fleets) and copies the catalogs to `site/data/`.
2. `tests/test_vectors.py` fails if those files are stale.
3. `tests_js/parity.mjs` (Node in CI, before every Pages deploy) and `tests_js/parity.html` (any
   browser) recompute every vector with `planner.js` and compare: numbers to a relative
   tolerance of 1e-9, strings (commands, YAML, warnings, recommendations) exactly.

## Error model

Invalid input raises `PlannerError` (a `ValueError`). The CLI maps it to exit code 2 with a
one-line message, the API to HTTP 422, and the calculator shows it in the verdict banner. A model
that does not fit is **not** an error: it is a valid plan with `fits = false` and a reason.
