# 0001: Analytical roofline model instead of a discrete-event simulator

## Context

Capacity questions ("how many H200s for 400 users at 50 ms ITL?") come up before the hardware is
available. Simulators such as Vidur reproduce scheduler behaviour closely, but they need operator
profiles measured on the target GPU. That is the data you do not have when choosing which GPU to
buy. Pure VRAM calculators only answer "does it fit".

## Decision

Model each phase as a roofline, the maximum of compute time and memory time, with explicit MFU/MBU
efficiency factors. Add a closed-form, closed-loop concurrency model: round time, an M/D/1-style
TTFT wait, and ITL inflated by interleaved prefills. Compute everything from `config.json` and
datasheet numbers.

## Consequences

- Works for any GPU in the catalog without profiling. A plan evaluates in under a millisecond,
  so the SLO solver can scan concurrency exhaustively and the same math runs in a browser.
- Predicts means, not tails, and ignores scheduler details such as chunk sizes, preemption and
  prefix-cache hits. The docs say so, and the latency targets are labelled "mean".
- Accuracy depends on MFU and MBU, so calibration (ADR 0003) is a first-class command.
- If tail latency becomes a requirement, a simulator can use the same specs. The planner narrows
  the hardware shortlist down to the options worth profiling.
