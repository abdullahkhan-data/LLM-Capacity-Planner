# 0004: Complement guidellm/aiperf instead of building a load generator

## Context

Load generation is a solved and crowded space: guidellm (from the vLLM project), aiperf (the
successor to genai-perf), inference-benchmarker, genai-bench and others. These tools measure a
running server well. They cannot tell you which hardware to get before you have it.

## Decision

`capplan` plans and never sends traffic. It reads guidellm and aiperf/genai-perf exports through
format-tolerant readers (`calibrate.py`), so a measurement on one configuration improves the
predictions for others.

## Consequences

The project stays small and focused, and it gains value as the load-testing ecosystem grows
instead of competing with it. The readers have to follow upstream format changes. They look up
keys defensively, and the tests cover legacy layouts (`args.strategy` as well as
`config.strategy`).
