# 0002: Every non-derivable number is a named, documented, overridable assumption

## Context

Several inputs cannot be derived from first principles: achieved MFU and MBU, CUDA-graph memory,
non-torch overhead, the activation peak during vLLM's profiling run, and engine defaults that
change between vLLM versions. Calculators often bury these constants, so users cannot tell an
estimate from a fact.

## Decision

- Collect them in typed, validated dataclasses (`VllmAssumptions`, `Efficiency`).
- List each one in the assumption register (`docs/methodology.md`, section 12) with its default,
  the reason for it, and how to replace it with a measurement.
- Show them in every output. The CLI prints an assumptions line, JSON output includes them, and
  the calculator has an assumptions panel.
- Prices are always user inputs. The catalog's prices exist only as UI placeholders labelled
  "example".

## Consequences

Users can see why two tools disagree and can override any constant. The defaults are deliberately
round numbers (0.5, 0.7, 0.5 GiB) so nobody mistakes them for measurements.
