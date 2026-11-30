"""Optional HTTP API (``pip install 'llm-capacity-planner[api]'``).

Run with ``uvicorn capacity_planner.server:app``; OpenAPI docs are served at
``/docs``. The service is stateless and never fetches anything from the
network: models are limited to the bundled catalog or an inline
``config.json`` object in the request body.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from capacity_planner import __version__
from capacity_planner.calibrate import Measurement, fit_efficiency
from capacity_planner.deploy import DeployOptions
from capacity_planner.errors import PlannerError
from capacity_planner.fleet import FleetCandidate, TrafficProfile, plan_fleet
from capacity_planner.gpus import GPUS, get_gpu
from capacity_planner.memory import VllmAssumptions
from capacity_planner.models import BUNDLED_MODELS, ModelSpec, spec_from_hf_config
from capacity_planner.perf import DEFAULT_MBU, DEFAULT_MFU, Deployment, Efficiency
from capacity_planner.planner import CapacityPlan, plan
from capacity_planner.quant import get_quant, kv_dtype_bytes
from capacity_planner.report import fit_dict, fleet_dict, gpu_dict, model_dict, plan_dict
from capacity_planner.slo import SloTarget


class ModelRef(BaseModel):
    id: str | None = Field(None, description="Bundled model id, e.g. llama-3.1-8b.")
    hf_config: dict[str, Any] | None = Field(None, description="Inline Hugging Face config.json.")
    name: str = Field("custom", description="Name for an inline config.")

    def resolve(self) -> ModelSpec:
        if self.hf_config is not None:
            return spec_from_hf_config(self.hf_config, name=self.name)
        if self.id is None:
            raise PlannerError("provide either model.id or model.hf_config")
        if self.id not in BUNDLED_MODELS:
            raise PlannerError(f"unknown bundled model {self.id!r}")
        return BUNDLED_MODELS[self.id].spec()


class EngineSettings(BaseModel):
    gpu_memory_utilization: float = 0.9
    max_num_seqs: int = 256
    max_num_batched_tokens: int = 8192
    block_size: int = 16
    cuda_graph_gib: float = 0.5
    non_torch_gib: float = 0.5

    def to_assumptions(self) -> VllmAssumptions:
        return VllmAssumptions(**self.model_dump())


class PlanRequest(BaseModel):
    model: ModelRef
    gpu: str = "H100-SXM"
    tp: int = Field(1, ge=1, le=64)
    quant: str = "bf16"
    kv_dtype: str = "auto"
    ctx: int | None = Field(None, ge=1)
    prompt_tokens: int = Field(1024, ge=1)
    output_tokens: int = Field(256, ge=1)
    concurrency: int | None = Field(None, ge=1)
    ttft_ms: float | None = Field(None, gt=0)
    itl_ms: float | None = Field(None, gt=0)
    mfu: float = Field(DEFAULT_MFU, gt=0, le=1)
    mbu: float = Field(DEFAULT_MBU, gt=0, le=1)
    engine: EngineSettings = EngineSettings()

    def run(self) -> CapacityPlan:
        return plan(
            self.model.resolve(),
            self.gpu,
            tp=self.tp,
            quant=self.quant,
            kv_dtype=self.kv_dtype,
            ctx=self.ctx,
            prompt_tokens=self.prompt_tokens,
            output_tokens=self.output_tokens,
            concurrency=self.concurrency,
            ttft_ms=self.ttft_ms,
            itl_ms=self.itl_ms,
            efficiency=Efficiency(self.mfu, self.mbu),
            vllm=self.engine.to_assumptions(),
        )


class ManifestRequest(PlanRequest):
    platform: Literal["kubernetes", "openshift"] = "kubernetes"
    namespace: str | None = None
    replicas: int = Field(1, ge=1)
    image: str = "vllm/vllm-openai:latest"
    model_cache_pvc: str | None = None
    mig_profile: str | None = None


class CandidateIn(BaseModel):
    gpu: str
    tp: int = Field(1, ge=1)
    quant: str = "bf16"
    kv_dtype: str = "auto"
    usd_per_gpu_hour: float | None = Field(None, ge=0)


class FleetRequest(BaseModel):
    model: ModelRef
    candidates: list[CandidateIn] = Field(min_length=1, max_length=50)
    requests_per_s: float = Field(gt=0)
    peak_factor: float = Field(1.0, ge=1)
    prompt_tokens_mean: int = Field(ge=1)
    output_tokens_mean: int = Field(ge=1)
    prompt_tokens_max: int | None = Field(None, ge=1)
    output_tokens_max: int | None = Field(None, ge=1)
    ttft_ms: float = Field(gt=0)
    itl_ms: float = Field(gt=0)
    min_replicas: int = Field(1, ge=1)
    mfu: float = Field(DEFAULT_MFU, gt=0, le=1)
    mbu: float = Field(DEFAULT_MBU, gt=0, le=1)
    engine: EngineSettings = EngineSettings()


class MeasurementIn(BaseModel):
    label: str = "run"
    concurrency: float = Field(gt=0)
    prompt_tokens: float = Field(gt=0)
    output_tokens: float = Field(gt=0)
    ttft_ms: float | None = Field(None, gt=0)
    itl_ms: float | None = Field(None, gt=0)


class CalibrateRequest(BaseModel):
    model: ModelRef
    gpu: str
    tp: int = Field(1, ge=1)
    quant: str = "bf16"
    kv_dtype: str = "auto"
    measurements: list[MeasurementIn] = Field(min_length=1, max_length=500)


def create_app() -> FastAPI:
    api = FastAPI(
        title="LLM Capacity Planner",
        version=__version__,
        description="First-principles sizing for vLLM deployments: memory, latency, SLOs, fleet cost, manifests.",
    )

    def guard(exc: PlannerError) -> HTTPException:
        return HTTPException(status_code=422, detail=str(exc))

    @api.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @api.get("/v1/models")
    def list_models() -> list[dict[str, Any]]:
        return [{**model_dict(m.spec()), "hf_repo": m.hf_repo} for m in BUNDLED_MODELS.values()]

    @api.get("/v1/gpus")
    def list_gpus() -> list[dict[str, Any]]:
        return [gpu_dict(g) for g in GPUS.values()]

    @api.post("/v1/plan")
    def plan_endpoint(req: PlanRequest) -> dict[str, Any]:
        try:
            p = req.run()
            return {**plan_dict(p), "vllm_command": p.vllm_command()}
        except PlannerError as exc:
            raise guard(exc) from exc

    @api.post("/v1/manifests", response_class=PlainTextResponse)
    def manifests_endpoint(req: ManifestRequest) -> str:
        try:
            p = req.run()
            return p.k8s_yaml(
                DeployOptions(
                    image=req.image,
                    platform=req.platform,
                    namespace=req.namespace,
                    replicas=req.replicas,
                    model_cache_pvc=req.model_cache_pvc,
                    mig_profile=req.mig_profile,
                )
            )
        except PlannerError as exc:
            raise guard(exc) from exc

    @api.post("/v1/fleet")
    def fleet_endpoint(req: FleetRequest) -> dict[str, Any]:
        try:
            spec = req.model.resolve()
            candidates = [
                FleetCandidate(get_gpu(c.gpu), c.tp, c.quant, c.kv_dtype, c.usd_per_gpu_hour) for c in req.candidates
            ]
            traffic = TrafficProfile(
                req.requests_per_s,
                req.prompt_tokens_mean,
                req.output_tokens_mean,
                req.prompt_tokens_max,
                req.output_tokens_max,
                req.peak_factor,
            )
            result = plan_fleet(
                spec,
                candidates,
                traffic,
                SloTarget(req.ttft_ms, req.itl_ms),
                Efficiency(req.mfu, req.mbu),
                req.engine.to_assumptions(),
                req.min_replicas,
            )
            return fleet_dict(result)
        except PlannerError as exc:
            raise guard(exc) from exc

    @api.post("/v1/calibrate")
    def calibrate_endpoint(req: CalibrateRequest) -> dict[str, Any]:
        try:
            dep = Deployment(
                req.model.resolve(), get_gpu(req.gpu), get_quant(req.quant), kv_dtype_bytes(req.kv_dtype), req.tp
            )
            points = [
                Measurement(m.label, m.concurrency, m.prompt_tokens, m.output_tokens, m.ttft_ms, m.itl_ms)
                for m in req.measurements
            ]
            return fit_dict(fit_efficiency(dep, points))
        except PlannerError as exc:
            raise guard(exc) from exc

    return api


app = create_app()
