// Shared JS/Python parity checks, used by parity.mjs (Node) and parity.html (browser).
// `planner` is the site/planner.js module; `vectors` is site/vectors.json.

function close(a, b, tol) {
  if (a === b) return true;
  if (typeof a === "number" && typeof b === "number") {
    if (!Number.isFinite(a) || !Number.isFinite(b)) return false;
    return Math.abs(a - b) <= tol * Math.max(Math.abs(a), Math.abs(b));
  }
  if (Array.isArray(a) && Array.isArray(b)) {
    return a.length === b.length && a.every((x, i) => close(x, b[i], tol));
  }
  if (a === null || b === null || a === undefined || b === undefined) return (a ?? null) === (b ?? null);
  return false;
}

export function runParity(planner, vectors, modelsJson, gpusJson) {
  planner.loadCatalog(modelsJson, gpusJson);
  const tol = vectors.rel_tol;
  const failures = [];
  let checks = 0;
  const expect = (where, key, actual, expected) => {
    checks += 1;
    if (!close(actual, expected, tol)) failures.push(`${where} ${key}: js=${JSON.stringify(actual)} py=${JSON.stringify(expected)}`);
  };

  const plans = vectors.plan.map((c, i) => {
    const w = c.input;
    const where = `plan[${i}] ${w.model}/${w.gpu}x${w.tp}/${w.quant}`;
    const p = planner.plan({
      model: w.model, gpu: w.gpu, tp: w.tp, quant: w.quant, kvDtype: w.kv_dtype, ctx: w.ctx,
      promptTokens: w.prompt, outputTokens: w.output, ttftMs: w.ttft_ms, itlMs: w.itl_ms, mfu: w.mfu, mbu: w.mbu,
      vllm: { gpuMemoryUtilization: w.gpu_memory_utilization, maxNumSeqs: w.max_num_seqs },
    });
    const spec = p.deployment.spec;
    const pb = planner.paramBreakdown(spec);
    const m = p.memory;
    const actual = {
      params_total: pb.total,
      params_active: pb.active,
      compute_params: pb.computeParams,
      weights_bytes: p.deployment.weights.total,
      prefill_flops: planner.prefillFlops(spec, w.prompt),
      kv_bytes_per_token: m.kvBytesPerToken,
      kv_bytes_per_seq: m.kvBytesPerSeq,
      activation_bytes: m.activationBytes,
      kv_pool_bytes: m.kvPoolBytes,
      kv_cache_tokens: m.kvCacheTokens,
      max_concurrent_seqs: m.maxConcurrentSeqs,
      fits: m.fits,
      warnings: m.warnings,
      slo_max_concurrency: p.slo ? p.slo.maxConcurrency : 0,
      slo_limited_by: p.slo ? p.slo.limitedBy : null,
      max_num_seqs: p.maxNumSeqs,
      vllm_command: p.vllmCommand(),
      notes: p.notes(),
      sharing: p.sharing().map((s) => s.note),
    };
    if (p.perf) {
      Object.assign(actual, {
        concurrency: p.perf.concurrency,
        prefill_s: p.perf.prefill.seconds,
        decode_s: p.perf.decode.seconds,
        ttft_s: p.perf.ttftS,
        itl_s: p.perf.itlS,
        output_tokens_per_s: p.perf.outputTokensPerS,
        requests_per_s: p.perf.requestsPerS,
      });
    }
    for (const [key, expected] of Object.entries(c.output)) expect(where, key, actual[key], expected);
    return p;
  });

  vectors.manifests.forEach((c, i) => {
    const w = c.input;
    const yaml = plans[w.case].k8sYaml(planner.deployOptions({
      platform: w.platform, namespace: w.namespace, replicas: w.replicas, modelCachePvc: w.model_cache_pvc,
    }));
    expect(`manifest[${i}]`, "k8s_yaml", yaml, c.output.k8s_yaml);
  });

  vectors.parse.forEach((c, i) => {
    const spec = planner.specFromHfConfig(c.input.config, c.input.name);
    const pb = planner.paramBreakdown(spec);
    const actual = {
      params_total: pb.total,
      params_active: pb.active,
      sliding_layers: spec.slidingLayers.map(Number),
      moe_layers: spec.moeLayers.map(Number),
      sliding_window: spec.slidingWindow,
      tie_word_embeddings: spec.tieWordEmbeddings,
      attention_label: planner.attentionLabel(spec),
    };
    for (const [key, expected] of Object.entries(c.output)) expect(`parse[${i}] ${c.input.name}`, key, actual[key], expected);
  });

  vectors.fleet.forEach((c, i) => {
    const w = c.input;
    const spec = planner.modelSpec(w.model);
    const candidates = w.candidates.map((x) => ({
      gpu: planner.getGpu(x.gpu), tp: x.tp, quant: x.quant, kvDtype: x.kv_dtype, usdPerGpuHour: x.usd,
    }));
    const traffic = planner.trafficProfile({
      requestsPerS: w.rps, promptMean: w.prompt, outputMean: w.output, promptMax: w.prompt_max,
      outputMax: w.output_max, peakFactor: w.peak_factor,
    });
    const result = planner.planFleet(spec, candidates, traffic, { ttftMs: w.ttft_ms, itlMs: w.itl_ms },
      planner.efficiency(), planner.vllmAssumptions(), w.min_replicas ?? 1);
    expect(`fleet[${i}]`, "recommendation", result.recommendation, c.output.recommendation);
    c.output.options.forEach((o, j) => {
      const a = result.options[j];
      const actual = {
        label: planner.candidateLabel(a.candidate),
        feasible: a.feasible,
        max_concurrency: a.slo ? a.slo.maxConcurrency : 0,
        replicas: a.replicas,
        gpus: a.gpus,
        requests_per_s_per_replica: a.requestsPerSPerReplica,
        usd_per_hour: a.usdPerHour,
        usd_per_million_output: a.usdPerMillionOutput,
        reason: a.reason,
      };
      for (const [key, expected] of Object.entries(o)) expect(`fleet[${i}].options[${j}]`, key, actual[key], expected);
    });
  });

  return { checks, failures };
}
