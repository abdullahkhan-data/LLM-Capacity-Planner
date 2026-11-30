# 0003: Calibrate with two efficiency factors fitted in log space

## Context

Load generators produce TTFT and ITL at several concurrency levels. We want to use those results
to improve predictions for other configurations (more replicas, longer prompts, a different TP
size) without overfitting a handful of runs.

## Decision

Fit exactly two parameters, prefill MFU and decode MBU, by least squares on log-errors of mean
TTFT and ITL. The optimizer is a deterministic grid followed by a pattern search, so there is no
SciPy dependency. Report per-run residuals, RMSE of log error and mean absolute percentage error.
Warn when the fit is underdetermined (two or fewer residuals).

## Alternatives considered

- **Per-term coefficients** (separate factors for attention, MLP and communication): these
  overfit the typical 4-6 run sweep.
- **A fixed overhead per step**: useful for small models where CPU scheduling dominates. It is
  deferred until real calibration data shows the need, and would be added as a third, optional
  parameter.
- **Least squares in linear space**: the longest latency dominates the fit. Log space weights a
  10% miss equally at 20 ms and at 2 s.

## Consequences

Fitted factors are easy to interpret ("this setup reaches 63% of HBM bandwidth in decode") and
transfer within a hardware family. The fit cannot identify MFU when every measured prefill is
memory-bound, and the tests check for that case.
