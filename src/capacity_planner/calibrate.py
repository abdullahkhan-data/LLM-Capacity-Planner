"""Read load-generator results (guidellm, aiperf, genai-perf) and fit MFU/MBU.

The readers implement the documented export formats:

* **guidellm** ``benchmarks.json``: ``benchmarks[*].metrics.<metric>.successful``
  distribution summaries (``mean``, ``median``, ``percentiles.p95`` ...), with
  the scheduling strategy under ``benchmarks[*].config.strategy`` (``args``
  in older releases).
* **aiperf** ``profile_export_aiperf.json``: top-level metric blocks such as
  ``time_to_first_token: {"unit": "ms", "avg": ..., "p50": ...}``.
* **aiperf / genai-perf** ``profile_export_*.csv``: one row per metric with a
  ``Metric,avg,min,max,p99,...`` header, followed by a ``Metric,Value``
  section for scalar throughputs.

The fit minimises the squared log-error of predicted vs measured mean TTFT
and ITL over (MFU, MBU) with a deterministic grid + pattern search.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from capacity_planner.errors import PlannerError
from capacity_planner.perf import Deployment, Efficiency, perf_point


@dataclass(frozen=True, slots=True)
class Measurement:
    """One benchmark run at a fixed concurrency (latencies are means unless noted)."""

    label: str
    concurrency: float
    prompt_tokens: float
    output_tokens: float
    ttft_ms: float | None
    itl_ms: float | None
    output_tokens_per_s: float | None = None


# ----------------------------------------------------------------------- guidellm


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _guidellm_stat(metrics: Mapping[str, Any], name: str, stat: str) -> float | None:
    block = metrics.get(name)
    if not isinstance(block, Mapping):
        return None
    dist = block.get("successful", block)
    if not isinstance(dist, Mapping):
        return None
    if stat in ("mean", "median"):
        return _num(dist.get(stat))
    percentiles = dist.get("percentiles")
    if isinstance(percentiles, Mapping):
        return _num(percentiles.get(stat))
    return None


def _guidellm_concurrency(bench: Mapping[str, Any], metrics: Mapping[str, Any]) -> float | None:
    for holder in ("config", "args"):
        section = bench.get(holder)
        if isinstance(section, Mapping):
            strategy = section.get("strategy")
            if isinstance(strategy, Mapping):
                kind = strategy.get("type_")
                if kind == "synchronous":
                    return 1.0
                if kind == "concurrent" and _num(strategy.get("streams")) is not None:
                    return _num(strategy.get("streams"))
    return _guidellm_stat(metrics, "request_concurrency", "mean")


def read_guidellm(data: Mapping[str, Any], stat: str = "mean") -> list[Measurement]:
    """Parse a guidellm ``benchmarks.json`` report."""
    benchmarks = data.get("benchmarks")
    if not isinstance(benchmarks, list):
        raise PlannerError("guidellm report has no 'benchmarks' list")
    out: list[Measurement] = []
    for i, bench in enumerate(benchmarks):
        metrics = bench.get("metrics") if isinstance(bench, Mapping) else None
        if not isinstance(metrics, Mapping):
            continue
        conc = _guidellm_concurrency(bench, metrics)
        prompt = _guidellm_stat(metrics, "prompt_token_count", "mean")
        output = _guidellm_stat(metrics, "output_token_count", "mean")
        if conc is None or prompt is None or output is None:
            continue
        out.append(
            Measurement(
                label=f"guidellm[{i}] c={conc:g}",
                concurrency=conc,
                prompt_tokens=prompt,
                output_tokens=output,
                ttft_ms=_guidellm_stat(metrics, "time_to_first_token_ms", stat),
                itl_ms=_guidellm_stat(metrics, "inter_token_latency_ms", stat),
                output_tokens_per_s=_guidellm_stat(metrics, "output_tokens_per_second", "mean"),
            )
        )
    if not out:
        raise PlannerError("no usable benchmarks (need concurrency, token counts and latencies)")
    return out


# -------------------------------------------------------------------------- aiperf


def _find_key(obj: Any, key: str) -> Any:
    """Depth-first search for the first value stored under ``key``."""
    if isinstance(obj, Mapping):
        if key in obj and _num(obj[key]) is not None:
            return obj[key]
        for value in obj.values():
            found = _find_key(value, key)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = _find_key(value, key)
            if found is not None:
                return found
    return None


def _aiperf_stat(data: Mapping[str, Any], name: str, stat: str) -> float | None:
    block = data.get(name)
    if not isinstance(block, Mapping):
        return None
    return _num(block.get("avg" if stat == "mean" else stat))


def read_aiperf_json(
    data: Mapping[str, Any], stat: str = "mean", concurrency: float | None = None
) -> list[Measurement]:
    """Parse an aiperf ``profile_export_aiperf.json`` (one run = one measurement)."""
    conc = concurrency
    if conc is None:
        conc = _num(_find_key(data.get("input_config", {}), "concurrency"))
    if conc is None:
        variation = _find_key(data.get("run_info", {}), "phases.profiling.concurrency")
        conc = _num(variation)
    if conc is None:
        raise PlannerError("concurrency not found in aiperf export; pass --concurrency")
    prompt = _aiperf_stat(data, "input_sequence_length", "mean")
    output = _aiperf_stat(data, "output_sequence_length", "mean")
    if prompt is None or output is None:
        raise PlannerError("aiperf export lacks input/output_sequence_length")
    return [
        Measurement(
            label=f"aiperf c={conc:g}",
            concurrency=conc,
            prompt_tokens=prompt,
            output_tokens=output,
            ttft_ms=_aiperf_stat(data, "time_to_first_token", stat),
            itl_ms=_aiperf_stat(data, "inter_token_latency", stat),
            output_tokens_per_s=_aiperf_stat(data, "output_token_throughput", "mean"),
        )
    ]


_UNIT_RE = re.compile(r"\s*\(.*?\)\s*")


def _norm_metric(name: str) -> str:
    return _UNIT_RE.sub(" ", name).strip().lower()


def _csv_sections(text: str) -> Iterator[list[list[str]]]:
    section: list[list[str]] = []
    for row in csv.reader(io.StringIO(text)):
        if row and row[0].lstrip().startswith("#"):
            continue  # comment line (not produced by the tools; allowed in examples)
        if not row or not any(cell.strip() for cell in row):
            if section:
                yield section
            section = []
        else:
            section.append([cell.strip() for cell in row])
    if section:
        yield section


def read_perf_csv(text: str, concurrency: float, stat: str = "mean") -> list[Measurement]:
    """Parse an aiperf or genai-perf ``profile_export_*.csv`` summary."""
    values: dict[str, float] = {}
    column = "avg" if stat == "mean" else stat
    for section in _csv_sections(text):
        header = [h.lower() for h in section[0]]
        if not header or header[0] != "metric":
            continue
        idx = header.index(column) if column in header else (header.index("value") if "value" in header else -1)
        if idx < 0:
            continue
        for row in section[1:]:
            if len(row) > idx:
                try:
                    values[_norm_metric(row[0])] = float(row[idx].replace(",", ""))
                except ValueError:
                    continue
    prompt = values.get("input sequence length")
    output = values.get("output sequence length")
    if prompt is None or output is None:
        raise PlannerError("CSV lacks Input/Output Sequence Length rows")
    return [
        Measurement(
            label=f"csv c={concurrency:g}",
            concurrency=concurrency,
            prompt_tokens=prompt,
            output_tokens=output,
            ttft_ms=values.get("time to first token"),
            itl_ms=values.get("inter token latency"),
            output_tokens_per_s=values.get("output token throughput"),
        )
    ]


def load_measurements(path: str | Path, stat: str = "mean", concurrency: float | None = None) -> list[Measurement]:
    """Detect the format of ``path`` and parse it."""
    p = Path(path)
    text = p.read_text("utf-8")
    if p.suffix.lower() == ".csv":
        if concurrency is None:
            raise PlannerError("CSV exports do not record concurrency; pass --concurrency")
        return read_perf_csv(text, concurrency, stat)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise PlannerError(f"{p} is neither CSV nor valid JSON: {exc}") from exc
    if not isinstance(data, Mapping):
        raise PlannerError(f"{p}: expected a JSON object")
    if "benchmarks" in data:
        return read_guidellm(data, stat)
    if "time_to_first_token" in data or "inter_token_latency" in data:
        return read_aiperf_json(data, stat, concurrency)
    raise PlannerError(f"{p}: unrecognised format (expected guidellm or aiperf export)")


# ----------------------------------------------------------------------------- fit


@dataclass(frozen=True, slots=True)
class Residual:
    label: str
    metric: str  # "ttft" or "itl"
    measured_ms: float
    predicted_ms: float

    @property
    def rel_error(self) -> float:
        return self.predicted_ms / self.measured_ms - 1.0


@dataclass(frozen=True, slots=True)
class FitResult:
    efficiency: Efficiency
    residuals: tuple[Residual, ...]
    loss: float

    @property
    def rmse_log(self) -> float:
        return math.sqrt(self.loss / len(self.residuals)) if self.residuals else 0.0

    @property
    def underdetermined(self) -> bool:
        """Two parameters fitted to two or fewer residuals always fit exactly."""
        return len(self.residuals) <= 2

    @property
    def mean_abs_pct_error(self) -> float:
        if not self.residuals:
            return 0.0
        return 100.0 * sum(abs(r.rel_error) for r in self.residuals) / len(self.residuals)


def _residuals(dep: Deployment, points: Sequence[Measurement], eff: Efficiency) -> list[Residual]:
    out: list[Residual] = []
    for m in points:
        pred = perf_point(
            dep,
            max(1, round(m.prompt_tokens)),
            max(1, round(m.output_tokens)),
            max(1, round(m.concurrency)),
            eff,
        )
        if m.ttft_ms is not None and m.ttft_ms > 0:
            out.append(Residual(m.label, "ttft", m.ttft_ms, pred.ttft_s * 1e3))
        if m.itl_ms is not None and m.itl_ms > 0:
            out.append(Residual(m.label, "itl", m.itl_ms, pred.itl_s * 1e3))
    return out


def _loss(residuals: Sequence[Residual]) -> float:
    return sum(math.log(r.predicted_ms / r.measured_ms) ** 2 for r in residuals)


def fit_efficiency(
    dep: Deployment,
    points: Sequence[Measurement],
    bounds: tuple[float, float] = (0.01, 1.0),
) -> FitResult:
    """Least-squares (in log space) fit of MFU and MBU to measured TTFT/ITL."""
    if not points:
        raise PlannerError("no measurements to fit")
    if not _residuals(dep, points, Efficiency()):
        raise PlannerError("measurements contain no TTFT or ITL values")
    lo, hi = math.log(bounds[0]), math.log(bounds[1])

    def evaluate(x: float, y: float) -> float:
        return _loss(_residuals(dep, points, Efficiency(math.exp(x), math.exp(y))))

    steps = 24
    grid = [lo + (hi - lo) * i / steps for i in range(steps + 1)]
    scored = sorted((evaluate(x, y), x, y) for x in grid for y in grid)

    # The roofline takes max(compute time, memory time), so the loss has kinks along
    # diagonal ridges where both bounds are close. A compass search restricted to the
    # axes can stall on such a ridge, so we also step diagonally and refine the best
    # few grid cells independently, keeping the overall best.
    directions = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)]
    directions += [(dx, dy) for dx in (1.0, -1.0) for dy in (1.0, -1.0)]

    def refine(best: float, bx: float, by: float) -> tuple[float, float, float]:
        step = (hi - lo) / steps
        while step > 1e-7:
            improved = False
            for dx, dy in directions:
                x = min(max(bx + dx * step, lo), hi)
                y = min(max(by + dy * step, lo), hi)
                value = evaluate(x, y)
                if value < best - 1e-15:
                    best, bx, by, improved = value, x, y, True
            if not improved:
                step /= 2
        return best, bx, by

    _, best_x, best_y = min(refine(*start) for start in scored[:5])
    eff = Efficiency(math.exp(best_x), math.exp(best_y))
    residuals = _residuals(dep, points, eff)
    return FitResult(eff, tuple(residuals), _loss(residuals))
