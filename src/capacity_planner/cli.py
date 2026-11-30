"""``capplan`` command-line interface. Every command accepts ``--json`` for scripting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from capacity_planner import __version__
from capacity_planner.calibrate import fit_efficiency, load_measurements
from capacity_planner.deploy import DeployOptions
from capacity_planner.errors import PlannerError
from capacity_planner.fleet import FleetCandidate, TrafficProfile, plan_fleet
from capacity_planner.gpus import GIB, GPUS, get_gpu
from capacity_planner.memory import VllmAssumptions, kv_bytes_per_token
from capacity_planner.models import BUNDLED_MODELS, load_model, param_breakdown
from capacity_planner.perf import DEFAULT_MBU, DEFAULT_MFU, Deployment, Efficiency, perf_point
from capacity_planner.planner import CapacityPlan, plan
from capacity_planner.quant import get_quant, kv_dtype_bytes
from capacity_planner.report import (
    SCHEMA_VERSION,
    deployment_dict,
    fit_dict,
    fleet_dict,
    gpu_dict,
    memory_dict,
    model_dict,
    perf_dict,
    plan_dict,
    slo_dict,
)
from capacity_planner.slo import SloTarget, solve_slo

app = typer.Typer(
    help="Plan LLM serving capacity from first principles: memory, latency, SLOs, cost and deployment manifests.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()

ModelArg = Annotated[
    str, typer.Argument(help="Bundled id (see `capplan models`), path to config.json, or hf:org/name.")
]
GpuOpt = Annotated[str, typer.Option("--gpu", "-g", help="GPU id (see `capplan gpus`).")]
TpOpt = Annotated[int, typer.Option("--tp", help="Tensor-parallel size (GPUs per replica).")]
QuantOpt = Annotated[str, typer.Option("--quant", "-q", help="bf16, fp16, fp8, int8, awq, gptq, mxfp4.")]
KvOpt = Annotated[str, typer.Option("--kv-dtype", help="KV-cache dtype: auto/bf16/fp16 (2 bytes) or fp8 (1 byte).")]
CtxOpt = Annotated[int, typer.Option("--ctx", help="Max sequence length (vLLM --max-model-len).")]
PromptOpt = Annotated[int, typer.Option("--prompt", "-p", help="Prompt tokens per request (mean).")]
OutputOpt = Annotated[int, typer.Option("--output", "-o", help="Output tokens per request (mean).")]
MfuOpt = Annotated[float, typer.Option("--mfu", help="Prefill model-FLOPs utilisation (assumption).")]
MbuOpt = Annotated[float, typer.Option("--mbu", help="Decode memory-bandwidth utilisation (assumption).")]
UtilOpt = Annotated[float, typer.Option("--gpu-memory-utilization", help="vLLM --gpu-memory-utilization.")]
SeqsOpt = Annotated[int, typer.Option("--max-num-seqs", help="vLLM --max-num-seqs upper bound.")]
TtftOpt = Annotated[float, typer.Option("--ttft-ms", help="Mean time-to-first-token target (ms).")]
ItlOpt = Annotated[float, typer.Option("--itl-ms", help="Mean inter-token latency target (ms).")]
JsonOpt = Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON instead of tables.")]
PriceOpt = Annotated[list[str] | None, typer.Option("--price", help="GPU=USD per GPU-hour (your price); repeat.")]
ExamplePricesOpt = Annotated[
    bool, typer.Option("--example-prices", help="Fill missing prices with illustrative placeholders (not quotes).")
]


def _gib(value: float) -> str:
    return f"{value / GIB:,.2f} GiB"


def _params(value: int) -> str:
    return f"{value / 1e9:,.2f} B" if value >= 1e9 else f"{value / 1e6:,.1f} M"


def _emit_json(data: Any) -> None:
    typer.echo(json.dumps(data, indent=2, allow_nan=False))


def _fail(exc: Exception) -> typer.Exit:
    console.print(f"[bold red]error:[/] {exc}")
    return typer.Exit(code=2)


def _vllm(util: float, max_num_seqs: int) -> VllmAssumptions:
    return VllmAssumptions(gpu_memory_utilization=util, max_num_seqs=max_num_seqs)


def _deployment(model: str, gpu: str, tp: int, quant: str, kv_dtype: str, util: float, max_num_seqs: int) -> Deployment:
    return Deployment(
        load_model(model), get_gpu(gpu), get_quant(quant), kv_dtype_bytes(kv_dtype), tp, _vllm(util, max_num_seqs)
    )


def _assumptions_note(dep: Deployment, eff: Efficiency | None = None) -> str:
    a = dep.vllm
    text = (
        f"assumptions: gpu_memory_utilization={a.gpu_memory_utilization}, block_size={a.block_size}, "
        f"max_num_seqs={a.max_num_seqs}, max_num_batched_tokens={a.max_num_batched_tokens}, "
        f"cuda_graphs={a.cuda_graph_gib} GiB, non-torch={a.non_torch_gib} GiB"
    )
    if eff is not None:
        text += f", MFU={eff.mfu:.2f}, MBU={eff.mbu:.2f} (uncalibrated unless fitted)"
    return text


def _prices(items: list[str] | None, use_examples: bool) -> dict[str, float]:
    prices: dict[str, float] = {}
    for item in items or []:
        name, sep, value = item.partition("=")
        if not sep:
            raise PlannerError(f"--price expects GPU=USD_PER_HOUR, got {item!r}")
        try:
            prices[get_gpu(name).id] = float(value)
        except ValueError as exc:
            raise PlannerError(f"bad price in {item!r}") from exc
    if use_examples:
        for g in GPUS.values():
            prices.setdefault(g.id, g.example_usd_per_hour)
    return prices


def _show_version(value: bool) -> None:
    if value:
        typer.echo(f"capplan {__version__}")
        raise typer.Exit


@app.callback()
def _main(
    version: Annotated[
        bool, typer.Option("--version", help="Show the version and exit.", callback=_show_version, is_eager=True)
    ] = False,
) -> None:
    """Plan LLM serving capacity from first principles."""


# ------------------------------------------------------------------------- catalogs


@app.command()
def models(as_json: JsonOpt = False) -> None:
    """List bundled model specs."""
    if as_json:
        _emit_json([{**model_dict(m.spec()), "hf_repo": m.hf_repo} for m in BUNDLED_MODELS.values()])
        return
    table = Table(title="Bundled models (HF config.json snapshots)")
    for col in ("id", "type", "total", "active", "attention", "KV/token bf16", "max ctx"):
        table.add_column(col, justify="left" if col in ("id", "type", "attention") else "right")
    for model in BUNDLED_MODELS.values():
        spec = model.spec()
        p = param_breakdown(spec)
        table.add_row(
            model.id,
            spec.model_type + (" (MoE)" if spec.is_moe else ""),
            _params(p.total),
            _params(p.active),
            spec.attention_label,
            f"{kv_bytes_per_token(spec, 2):,} B",
            f"{spec.max_position_embeddings:,}",
        )
    console.print(table)


@app.command()
def gpus(as_json: JsonOpt = False) -> None:
    """List the GPU catalog (dense tensor-core peaks)."""
    if as_json:
        _emit_json([gpu_dict(g) for g in GPUS.values()])
        return
    table = Table(title="GPU catalog (dense peaks, datasheet values)")
    for col in ("id", "memory", "bandwidth", "BF16/FP16 TFLOPS", "FP8 TFLOPS", "MIG"):
        table.add_column(col, justify="left" if col in ("id", "MIG") else "right")
    for gpu in GPUS.values():
        table.add_row(
            gpu.id,
            f"{gpu.memory_gib:g} GiB",
            f"{gpu.bandwidth_gbps:,.0f} GB/s",
            f"{gpu.bf16_tflops:,.1f}" + ("" if gpu.bf16_supported else " (FP16)"),
            "-" if gpu.fp8_tflops is None else f"{gpu.fp8_tflops:,.1f}",
            "yes" if gpu.mig_profiles else "-",
        )
    console.print(table)
    console.print("[dim]Sources are listed per GPU in src/capacity_planner/data/gpus.json.[/]")


# ----------------------------------------------------------------------------- size


@app.command()
def size(
    model: ModelArg,
    gpu: GpuOpt = "H100-SXM",
    tp: TpOpt = 1,
    quant: QuantOpt = "bf16",
    ctx: CtxOpt = 8192,
    kv_dtype: KvOpt = "auto",
    concurrency: Annotated[int, typer.Option("--concurrency", "-c", help="Sequences to show in the breakdown.")] = 0,
    gpu_memory_utilization: UtilOpt = 0.9,
    max_num_seqs: SeqsOpt = 256,
    as_json: JsonOpt = False,
) -> None:
    """Memory plan: weights, KV cache, vLLM budget and max concurrent sequences."""
    try:
        dep = _deployment(model, gpu, tp, quant, kv_dtype, gpu_memory_utilization, max_num_seqs)
        mem = dep.memory(ctx)
    except PlannerError as exc:
        raise _fail(exc) from exc
    if as_json:
        _emit_json(
            {
                "schema_version": SCHEMA_VERSION,
                "model": model_dict(dep.spec),
                "deployment": deployment_dict(dep),
                "memory": memory_dict(mem),
            }
        )
        return
    spec = dep.spec
    p = param_breakdown(spec)
    info = Table(title=f"{spec.name}  ({spec.attention_label})", show_header=False)
    info.add_column("item")
    info.add_column("value", justify="right")
    weights_total = dep.weights.total
    info.add_row("parameters (total / active)", f"{_params(p.total)} / {_params(p.active)}")
    info.add_row(
        f"weights @ {dep.quant.name} ({dep.quant.bits_per_weight:g} bit)",
        f"{weights_total / 1e9:,.2f} GB ({_gib(weights_total)})",
    )
    info.add_row(f"KV cache per token, per GPU (tp={tp})", f"{mem.kv_bytes_per_token:,} B")
    info.add_row(f"KV cache per {ctx:,}-token sequence, per GPU", _gib(mem.kv_bytes_per_seq))
    console.print(info)

    table = Table(title=f"Per-GPU memory: {dep.gpu.id} x{tp}, KV {kv_dtype}")
    table.add_column("component")
    table.add_column("per GPU", justify="right")
    shown = concurrency or min(max(mem.max_concurrent_seqs, 0), dep.vllm.max_num_seqs)
    rows = [
        ("GPU memory", mem.gpu_total_bytes),
        (f"reserved (1 - {dep.vllm.gpu_memory_utilization})", mem.reserved_bytes),
        ("weights", mem.weights_bytes),
        ("activations (estimate)", mem.activation_bytes),
        ("CUDA graphs + runtime (assumed)", mem.cuda_graph_bytes + mem.non_torch_bytes),
        ("KV cache pool", mem.kv_pool_bytes),
        (f"  used by {shown} x {ctx:,}-token seqs", mem.kv_used_bytes(shown)),
    ]
    for name, value in rows:
        table.add_row(name, _gib(value))
    table.add_row("KV cache capacity", f"{mem.kv_cache_tokens:,} tokens")
    table.add_row(f"max concurrent {ctx:,}-token seqs", f"{mem.max_concurrent_seqs:,}")
    console.print(table)
    if mem.fits:
        cap = min(mem.max_concurrent_seqs, dep.vllm.max_num_seqs)
        console.print(f"[bold green]FITS[/]: up to {cap:,} concurrent {ctx:,}-token sequences per replica")
    else:
        console.print("[bold red]DOES NOT FIT[/]")
    for warning in mem.warnings:
        console.print(f"[yellow]warning:[/] {warning}")
    console.print(f"[dim]{_assumptions_note(dep)}[/]")


# ----------------------------------------------------------------------------- perf


def _parse_ints(text: str) -> list[int]:
    try:
        values = [int(v) for v in text.split(",") if v.strip()]
    except ValueError as exc:
        raise PlannerError(f"expected comma-separated integers, got {text!r}") from exc
    if not values or min(values) < 1:
        raise PlannerError("values must be >= 1")
    return values


@app.command()
def perf(
    model: ModelArg,
    gpu: GpuOpt = "H100-SXM",
    tp: TpOpt = 1,
    quant: QuantOpt = "bf16",
    kv_dtype: KvOpt = "auto",
    prompt: PromptOpt = 1024,
    output: OutputOpt = 256,
    concurrency: Annotated[str, typer.Option("--concurrency", "-c", help="Comma-separated levels.")] = "1,4,16,64",
    mfu: MfuOpt = DEFAULT_MFU,
    mbu: MbuOpt = DEFAULT_MBU,
    gpu_memory_utilization: UtilOpt = 0.9,
    max_num_seqs: SeqsOpt = 256,
    as_json: JsonOpt = False,
) -> None:
    """Predicted TTFT, ITL and throughput at several concurrency levels."""
    try:
        dep = _deployment(model, gpu, tp, quant, kv_dtype, gpu_memory_utilization, max_num_seqs)
        eff = Efficiency(mfu, mbu)
        levels = _parse_ints(concurrency)
        mem = dep.memory(prompt + output)
        points = [perf_point(dep, prompt, output, c, eff) for c in levels]
    except PlannerError as exc:
        raise _fail(exc) from exc
    cap = min(max(mem.max_concurrent_seqs, 0), dep.vllm.max_num_seqs)
    if as_json:
        _emit_json(
            {
                "schema_version": SCHEMA_VERSION,
                "efficiency": {"mfu": eff.mfu, "mbu": eff.mbu},
                "concurrency_cap": cap,
                "points": [{**perf_dict(pt), "kv_fits": pt.concurrency <= cap} for pt in points],
            }
        )
        return
    table = Table(title=f"{dep.spec.name} on {dep.gpu.id} x{tp} ({quant}), {prompt} in / {output} out")
    for col in ("users", "TTFT ms", "ITL ms", "tok/s/user", "tok/s total", "req/s", "decode bound", "KV fits"):
        table.add_column(col, justify="right")
    for pt in points:
        table.add_row(
            str(pt.concurrency),
            f"{pt.ttft_s * 1e3:,.1f}",
            f"{pt.itl_s * 1e3:,.2f}",
            f"{pt.per_user_tokens_per_s:,.1f}",
            f"{pt.output_tokens_per_s:,.0f}",
            f"{pt.requests_per_s:,.2f}",
            pt.decode.bound,
            "yes" if pt.concurrency <= cap else "[red]no[/]",
        )
    console.print(table)
    console.print(f"[dim]{_assumptions_note(dep, eff)}[/]")


# ------------------------------------------------------------------------------ slo


@app.command()
def slo(
    model: ModelArg,
    gpu: Annotated[list[str], typer.Option("--gpu", "-g", help="GPU id; repeat to compare.")],
    tp: Annotated[list[int] | None, typer.Option("--tp", help="TP size; repeat to compare.")] = None,
    quant: QuantOpt = "bf16",
    kv_dtype: KvOpt = "auto",
    prompt: PromptOpt = 1024,
    output: OutputOpt = 256,
    ttft_ms: TtftOpt = 500.0,
    itl_ms: ItlOpt = 50.0,
    price: PriceOpt = None,
    example_prices: ExamplePricesOpt = False,
    mfu: MfuOpt = DEFAULT_MFU,
    mbu: MbuOpt = DEFAULT_MBU,
    gpu_memory_utilization: UtilOpt = 0.9,
    max_num_seqs: SeqsOpt = 256,
    as_json: JsonOpt = False,
) -> None:
    """Max concurrency per replica that meets TTFT/ITL targets, with $ per 1M output tokens."""
    try:
        eff = Efficiency(mfu, mbu)
        target = SloTarget(ttft_ms, itl_ms)
        prices = _prices(price, example_prices)
        spec = load_model(model)
        rows = []
        for gpu_name in gpu:
            gpu_obj = get_gpu(gpu_name)
            for tp_size in tp or [1]:
                try:
                    dep = Deployment(
                        spec,
                        gpu_obj,
                        get_quant(quant),
                        kv_dtype_bytes(kv_dtype),
                        tp_size,
                        _vllm(gpu_memory_utilization, max_num_seqs),
                    )
                except PlannerError as exc:
                    if not as_json:
                        console.print(f"[yellow]skip[/] {gpu_obj.id} x{tp_size}: {exc}")
                    continue
                rows.append((dep, solve_slo(dep, prompt, output, target, eff)))
    except PlannerError as exc:
        raise _fail(exc) from exc

    def cost(dep: Deployment, res: Any) -> float | None:
        if dep.gpu.id not in prices or res.point is None:
            return None
        return float(res.cost_per_million_output(prices[dep.gpu.id]))

    def sort_key(row: tuple[Deployment, Any]) -> tuple[int, float]:
        dep, res = row
        c = cost(dep, res)
        if res.point is None:
            return (2, 0.0)
        if c is not None:
            return (0, c)
        return (1, -res.max_concurrency / dep.tp)

    rows.sort(key=sort_key)
    if as_json:
        _emit_json(
            {
                "schema_version": SCHEMA_VERSION,
                "slo_target": {"ttft_ms": ttft_ms, "itl_ms": itl_ms},
                "efficiency": {"mfu": eff.mfu, "mbu": eff.mbu},
                "results": [
                    {
                        "gpu": dep.gpu.id,
                        "tp": dep.tp,
                        "usd_per_gpu_hour": prices.get(dep.gpu.id),
                        "usd_per_million_output_tokens": cost(dep, res),
                        **slo_dict(res),
                    }
                    for dep, res in rows
                ],
            }
        )
        return
    table = Table(title=f"SLO: mean TTFT <= {ttft_ms:g} ms, mean ITL <= {itl_ms:g} ms; {prompt} in / {output} out")
    cols = ["config", "users/replica", "limited by", "TTFT ms", "ITL ms", "tok/s/replica"]
    if prices:
        cols += ["$/GPU-hr", "$/1M out"]
    for col in cols:
        table.add_column(col, justify="left" if col in ("config", "limited by") else "right")
    for dep, res in rows:
        pt = res.point
        cells = [f"{dep.tp}x {dep.gpu.id}", f"{res.max_concurrency:,}", res.limited_by]
        cells += (
            [f"{pt.ttft_s * 1e3:,.0f}", f"{pt.itl_s * 1e3:,.1f}", f"{pt.output_tokens_per_s:,.0f}"]
            if pt
            else ["-", "-", "-"]
        )
        if prices:
            c = cost(dep, res)
            p = prices.get(dep.gpu.id)
            cells += [f"{p:.2f}" if p is not None else "-", f"{c:,.3f}" if c is not None else "-"]
        table.add_row(*cells)
    console.print(table)
    if example_prices:
        console.print("[yellow]Example prices are illustrative placeholders, not quotes. Pass --price GPU=USD.[/]")
    console.print(f"[dim]MFU={eff.mfu:.2f}, MBU={eff.mbu:.2f}; targets apply to mean predictions, not p95.[/]")


# ----------------------------------------------------------------------------- plan


def _plan_text(p: CapacityPlan, yaml_text: str) -> None:
    dep = p.deployment
    mem = p.memory
    verdict = "[bold green]FITS[/]" if mem.fits else "[bold red]DOES NOT FIT[/]"
    console.print(
        f"{verdict}  {dep.spec.name} on {dep.tp}x {dep.gpu.id} ({dep.quant.name}, KV {dep.kv_bytes * 8}-bit), "
        f"max-model-len {p.ctx:,}"
    )
    console.print(
        f"  KV pool {_gib(mem.kv_pool_bytes)}/GPU -> {mem.kv_cache_tokens:,} tokens, "
        f"{mem.max_concurrent_seqs:,} full-length sequences"
    )
    if p.slo is not None:
        console.print(f"  SLO-safe concurrency per replica: {p.slo.max_concurrency} (limited by {p.slo.limited_by})")
    if p.perf is not None:
        pt = p.perf
        console.print(
            f"  at {pt.concurrency} users: TTFT {pt.ttft_s * 1e3:,.0f} ms, ITL {pt.itl_s * 1e3:,.1f} ms, "
            f"{pt.output_tokens_per_s:,.0f} output tok/s"
        )
    console.print("\n[bold]vLLM command[/]")
    console.print(p.vllm_command(), markup=False, highlight=False)
    console.print("[bold]Kubernetes manifests[/]")
    console.print(yaml_text, markup=False, highlight=False)
    notes = p.notes() + [s.note for s in p.sharing()]
    if notes:
        console.print("[bold]Notes[/]")
        for note in notes:
            console.print(f"  - {note}", markup=False, highlight=False)


@app.command("plan")
def plan_cmd(
    model: ModelArg,
    gpu: GpuOpt = "H100-SXM",
    tp: TpOpt = 1,
    quant: QuantOpt = "bf16",
    kv_dtype: KvOpt = "auto",
    ctx: Annotated[int | None, typer.Option("--ctx", help="max-model-len (default prompt + output).")] = None,
    prompt: PromptOpt = 1024,
    output: OutputOpt = 256,
    ttft_ms: Annotated[float | None, typer.Option("--ttft-ms", help="TTFT target; enables the SLO solver.")] = None,
    itl_ms: Annotated[float | None, typer.Option("--itl-ms", help="ITL target; enables the SLO solver.")] = None,
    mfu: MfuOpt = DEFAULT_MFU,
    mbu: MbuOpt = DEFAULT_MBU,
    gpu_memory_utilization: UtilOpt = 0.9,
    max_num_seqs: SeqsOpt = 256,
    platform: Annotated[str, typer.Option("--platform", help="kubernetes or openshift.")] = "kubernetes",
    namespace: Annotated[str | None, typer.Option("--namespace", "-n")] = None,
    replicas: Annotated[int, typer.Option("--replicas")] = 1,
    image: Annotated[str, typer.Option("--image", help="Serving image; pin a version or digest.")] = (
        "vllm/vllm-openai:latest"
    ),
    model_cache_pvc: Annotated[str | None, typer.Option("--model-cache-pvc", help="PVC for the HF cache.")] = None,
    mig_profile: Annotated[str | None, typer.Option("--mig-profile", help="Request a MIG slice, e.g. 1g.20gb.")] = None,
    out_dir: Annotated[Path | None, typer.Option("--out-dir", help="Write plan.json, vllm-serve.sh, k8s.yaml.")] = None,
    as_json: JsonOpt = False,
) -> None:
    """Size a deployment and generate a vLLM command plus Kubernetes/OpenShift manifests."""
    try:
        p = plan(
            model,
            gpu,
            tp=tp,
            quant=quant,
            kv_dtype=kv_dtype,
            ctx=ctx,
            prompt_tokens=prompt,
            output_tokens=output,
            ttft_ms=ttft_ms,
            itl_ms=itl_ms,
            efficiency=Efficiency(mfu, mbu),
            vllm=_vllm(gpu_memory_utilization, max_num_seqs),
        )
        opts = DeployOptions(
            image=image,
            platform="openshift" if platform == "openshift" else "kubernetes",
            namespace=namespace,
            replicas=replicas,
            model_cache_pvc=model_cache_pvc,
            mig_profile=mig_profile,
        )
        if platform not in ("kubernetes", "openshift"):
            raise PlannerError("--platform must be kubernetes or openshift")
        yaml_text = p.k8s_yaml(opts)
    except PlannerError as exc:
        raise _fail(exc) from exc
    data = {**plan_dict(p), "vllm_command": p.vllm_command(), "k8s_yaml": yaml_text}
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "plan.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        (out_dir / "vllm-serve.sh").write_text("#!/usr/bin/env sh\nexec " + p.vllm_command(), encoding="utf-8")
        (out_dir / "k8s.yaml").write_text(yaml_text, encoding="utf-8")
    if as_json:
        _emit_json(data)
        return
    _plan_text(p, yaml_text)
    if out_dir is not None:
        console.print(f"[dim]wrote plan.json, vllm-serve.sh, k8s.yaml to {out_dir}[/]")


# ---------------------------------------------------------------------------- fleet


@app.command()
def fleet(
    model: ModelArg,
    option: Annotated[
        list[str], typer.Option("--option", help='Candidate "[N]xGPU[:quant[:kv]]", e.g. 2xL40S:fp8:fp8; repeat.')
    ],
    rps: Annotated[float, typer.Option("--rps", help="Average requests per second.")],
    peak_factor: Annotated[float, typer.Option("--peak-factor", help="Peak / average traffic.")] = 1.0,
    prompt: PromptOpt = 1024,
    output: OutputOpt = 256,
    prompt_max: Annotated[
        int | None, typer.Option("--prompt-max", help="Longest prompt (sizes max-model-len).")
    ] = None,
    output_max: Annotated[int | None, typer.Option("--output-max", help="Longest output.")] = None,
    ttft_ms: TtftOpt = 1000.0,
    itl_ms: ItlOpt = 50.0,
    min_replicas: Annotated[int, typer.Option("--min-replicas", help="Replica floor for availability (N+1).")] = 1,
    price: PriceOpt = None,
    example_prices: ExamplePricesOpt = False,
    mfu: MfuOpt = DEFAULT_MFU,
    mbu: MbuOpt = DEFAULT_MBU,
    gpu_memory_utilization: UtilOpt = 0.9,
    max_num_seqs: SeqsOpt = 256,
    as_json: JsonOpt = False,
) -> None:
    """Compare configurations for a traffic profile: GPUs, replicas, cost, ranked recommendation."""
    try:
        prices = _prices(price, example_prices)
        spec = load_model(model)
        candidates = [FleetCandidate.parse(o, prices) for o in option]
        traffic = TrafficProfile(rps, prompt, output, prompt_max, output_max, peak_factor)
        result = plan_fleet(
            spec,
            candidates,
            traffic,
            SloTarget(ttft_ms, itl_ms),
            Efficiency(mfu, mbu),
            _vllm(gpu_memory_utilization, max_num_seqs),
            min_replicas,
        )
    except PlannerError as exc:
        raise _fail(exc) from exc
    if as_json:
        _emit_json(fleet_dict(result))
        return
    table = Table(
        title=(
            f"{spec.name}: {rps:g} req/s avg (x{peak_factor:g} peak), {prompt} in / {output} out, "
            f"TTFT <= {ttft_ms:g} ms, ITL <= {itl_ms:g} ms"
        )
    )
    for col in ("#", "config", "users/replica", "limited by", "replicas", "GPUs", "peak util", "$/hour", "$/1M out"):
        table.add_column(col, justify="left" if col in ("config", "limited by") else "right")
    for i, o in enumerate(result.options, 1):
        if not o.feasible:
            table.add_row(str(i), o.candidate.label, "-", o.reason, "-", "-", "-", "-", "-")
            continue
        if o.slo is None:  # pragma: no cover - feasible options always carry an SLO result
            continue
        table.add_row(
            str(i),
            o.candidate.label,
            str(o.slo.max_concurrency),
            o.slo.limited_by,
            str(o.replicas),
            str(o.gpus),
            f"{o.peak_utilization:.0%}",
            "-" if o.usd_per_hour is None else f"{o.usd_per_hour:,.2f}",
            "-" if o.usd_per_million_output is None else f"{o.usd_per_million_output:,.3f}",
        )
    console.print(table)
    console.print(result.recommendation)
    if example_prices:
        console.print("[yellow]Example prices are illustrative placeholders, not quotes. Pass --price GPU=USD.[/]")


# ------------------------------------------------------------------------ calibrate


@app.command()
def calibrate(
    results: Annotated[Path, typer.Argument(help="guidellm benchmarks.json, aiperf JSON, or aiperf/genai-perf CSV.")],
    model: Annotated[str, typer.Option("--model", "-m", help="Model that was benchmarked.")],
    gpu: GpuOpt = "H100-SXM",
    tp: TpOpt = 1,
    quant: QuantOpt = "bf16",
    kv_dtype: KvOpt = "auto",
    concurrency: Annotated[
        float | None, typer.Option("--concurrency", help="Concurrency (required for CSV exports).")
    ] = None,
    stat: Annotated[str, typer.Option("--stat", help="Statistic to fit: mean (default) or median.")] = "mean",
    as_json: JsonOpt = False,
) -> None:
    """Fit MFU/MBU to measured TTFT/ITL and report residuals."""
    try:
        dep = _deployment(model, gpu, tp, quant, kv_dtype, 0.9, 256)
        points = load_measurements(results, stat=stat, concurrency=concurrency)
        fit = fit_efficiency(dep, points)
    except (PlannerError, OSError) as exc:
        raise _fail(exc) from exc
    if as_json:
        _emit_json(fit_dict(fit))
        return
    console.print(
        f"Fitted on {len(points)} run(s): [bold]MFU = {fit.efficiency.mfu:.3f}[/], "
        f"[bold]MBU = {fit.efficiency.mbu:.3f}[/]  "
        f"(RMSE of log error {fit.rmse_log:.3f}, mean |error| {fit.mean_abs_pct_error:.1f}%)"
    )
    if fit.underdetermined:
        console.print("[yellow]warning:[/] one run cannot validate the model; benchmark several concurrency levels.")
    table = Table(title="Residuals")
    for col in ("run", "metric", "measured ms", "predicted ms", "error"):
        table.add_column(col, justify="left" if col in ("run", "metric") else "right")
    for r in fit.residuals:
        table.add_row(r.label, r.metric, f"{r.measured_ms:,.2f}", f"{r.predicted_ms:,.2f}", f"{r.rel_error:+.1%}")
    console.print(table)
    console.print(
        f"[dim]Next: capplan perf {model} --gpu {dep.gpu.id} --mfu {fit.efficiency.mfu:.3f} "
        f"--mbu {fit.efficiency.mbu:.3f}[/]"
    )


if __name__ == "__main__":  # pragma: no cover
    app()
