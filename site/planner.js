// llm-capacity-planner: JavaScript port of the Python planner core.
//
// Every function mirrors one in src/capacity_planner/*.py with the same name
// (camelCase) and the same order of floating-point operations, so results agree
// to ~1e-12. tests_js/parity.mjs (Node, CI) and tests_js/parity.html (browser)
// check this against site/vectors.json, which Python generates.
//
// No DOM access here: the UI lives in app.js.

export class PlannerError extends Error {}

export const GIB = 1024 ** 3;
const ACT_BYTES = 2;
const LOGIT_BYTES = 4;
export const DEFAULT_MFU = 0.5;
export const DEFAULT_MBU = 0.7;
const HOURS_PER_MONTH = 730;

// ------------------------------------------------------------------- quant.py

const Q = (name, bits, groupSize, scaleBits, zeroBits, scope, compute, description) => ({
  name, bits, groupSize, scaleBits, zeroBits, scope, compute, description,
});

export const QUANT_SCHEMES = {
  bf16: Q("bf16", 16, 0, 0, 0, "linear", "bf16", "BF16 weights (unquantized)."),
  fp16: Q("fp16", 16, 0, 0, 0, "linear", "bf16", "FP16 weights (unquantized)."),
  fp8: Q("fp8", 8, 0, 0, 0, "linear", "fp8", "FP8 W8A8 (weight-only W8A16 on GPUs without FP8)."),
  int8: Q("int8", 8, 0, 0, 0, "linear", "bf16", "INT8 weight-only (W8A16)."),
  awq: Q("awq", 4, 128, 16, 4, "linear", "bf16", "INT4 AWQ, group 128, fp16 scale + 4-bit zero (W4A16)."),
  gptq: Q("gptq", 4, 128, 16, 4, "linear", "bf16", "INT4 GPTQ, group 128, fp16 scale + 4-bit zero (W4A16)."),
  mxfp4: Q("mxfp4", 4, 32, 8, 0, "experts", "bf16", "MXFP4 on MoE experts only (gpt-oss)."),
};

export const KV_DTYPE_BYTES = { auto: 2, bf16: 2, fp16: 2, fp8: 1, fp8_e4m3: 1, fp8_e5m2: 1 };

export function bitsPerWeight(q) {
  if (q.groupSize === 0) return q.bits;
  return q.bits + (q.scaleBits + q.zeroBits) / q.groupSize;
}

export function getQuant(name) {
  const aliases = { int4: "awq", "int4-awq": "awq", "int4-gptq": "gptq", bfloat16: "bf16", float16: "fp16", auto: "bf16" };
  let key = String(name).trim().toLowerCase();
  key = aliases[key] || key;
  if (!(key in QUANT_SCHEMES)) throw new PlannerError(`unknown quantization '${name}'`);
  return QUANT_SCHEMES[key];
}

export function kvDtypeBytes(name) {
  const key = String(name).trim().toLowerCase();
  if (!(key in KV_DTYPE_BYTES)) throw new PlannerError(`unknown KV-cache dtype '${name}'`);
  return KV_DTYPE_BYTES[key];
}

// ------------------------------------------------------------------ catalogs

let MODELS = {};
let GPUS = {};

export function loadCatalog(modelsJson, gpusJson) {
  MODELS = {};
  for (const m of modelsJson.models) MODELS[m.id] = m;
  GPUS = {};
  for (const g of gpusJson.gpus) GPUS[g.id] = g;
}

export const bundledModels = () => MODELS;
export const gpuCatalog = () => GPUS;

export function getGpu(ref) {
  if (typeof ref === "object") return ref;
  const norm = (s) => s.toLowerCase().replace(/[-_ ]/g, "");
  for (const g of Object.values(GPUS)) if (norm(g.id) === norm(ref)) return g;
  throw new PlannerError(`unknown GPU '${ref}'`);
}

// ------------------------------------------------------------------ models.py

const QKV_BIAS_TYPES = new Set(["qwen2", "qwen2_moe"]);
const QK_NORM_TYPES = new Set(["qwen3", "qwen3_moe", "gemma3", "gemma3_text", "olmo2"]);
const FOUR_NORM_TYPES = new Set(["gemma2", "gemma3", "gemma3_text"]);

function getInt(cfg, keys, dflt) {
  for (const key of keys) {
    const v = cfg[key];
    if (v !== undefined && v !== null) {
      if (typeof v !== "number") throw new PlannerError(`config field '${key}' must be a number, got ${JSON.stringify(v)}`);
      if (!Number.isInteger(v)) throw new PlannerError(`config field '${key}' must be an integer, got ${v}`);
      return v;
    }
  }
  if (dflt === undefined || dflt === null) throw new PlannerError(`config.json is missing required field '${keys[0]}'`);
  return dflt;
}

function range(n) {
  return Array.from({ length: n }, (_, i) => i);
}

function layerFlagsSliding(cfg, modelType, n) {
  const window = cfg.sliding_window;
  const layerTypes = cfg.layer_types;
  if (Array.isArray(layerTypes)) {
    if (layerTypes.length !== n) throw new PlannerError("layer_types length does not match num_hidden_layers");
    const flags = layerTypes.map((kind) => {
      if (kind === "sliding_attention") return true;
      if (kind === "full_attention") return false;
      throw new PlannerError(`unsupported layer type '${kind}' (only full/sliding attention)`);
    });
    if (flags.some(Boolean) && !window) throw new PlannerError("layer_types has sliding layers but sliding_window is not set");
    return flags;
  }
  if (!window) return range(n).map(() => false);
  if (modelType === "gemma2") return range(n).map((i) => i % 2 === 0);
  const pattern = cfg.sliding_window_pattern;
  if (Number.isInteger(pattern) && pattern > 0) return range(n).map((i) => (i + 1) % pattern !== 0);
  const useSw = cfg.use_sliding_window;
  if (useSw === false) return range(n).map(() => false);
  if (useSw === true && "max_window_layers" in cfg) {
    const first = getInt(cfg, ["max_window_layers"]);
    return range(n).map((i) => i >= first);
  }
  return range(n).map(() => true);
}

function moeLayerFlags(cfg, n) {
  if ("first_k_dense_replace" in cfg || "moe_layer_freq" in cfg) {
    const firstDense = getInt(cfg, ["first_k_dense_replace"], 0);
    const freq = getInt(cfg, ["moe_layer_freq"], 1);
    return range(n).map((i) => i >= firstDense && i % freq === 0);
  }
  if ("decoder_sparse_step" in cfg || "mlp_only_layers" in cfg) {
    const step = getInt(cfg, ["decoder_sparse_step"], 1);
    const rawOnly = cfg.mlp_only_layers || [];
    if (!Array.isArray(rawOnly)) throw new PlannerError("mlp_only_layers must be a list");
    const only = new Set(rawOnly.map(Number));
    return range(n).map((i) => !only.has(i) && (i + 1) % step === 0);
  }
  return range(n).map(() => true);
}

export function specFromHfConfig(cfgIn, name = "custom") {
  let cfg = cfgIn;
  if (cfg.text_config && typeof cfg.text_config === "object") {
    const { text_config: text, ...rest } = cfg;
    cfg = { ...rest, ...text };
  }
  const modelType = String(cfg.model_type ?? "unknown");
  const hidden = getInt(cfg, ["hidden_size", "d_model", "n_embd"]);
  const layers = getInt(cfg, ["num_hidden_layers", "n_layer", "num_layers"]);
  const heads = getInt(cfg, ["num_attention_heads", "n_head"]);
  const kvHeads = getInt(cfg, ["num_key_value_heads"], heads);
  const headDim = getInt(cfg, ["head_dim"], heads ? Math.floor(hidden / heads) : 0);
  const vocab = getInt(cfg, ["vocab_size"]);
  const maxPos = getInt(cfg, ["max_position_embeddings"], 0);
  if (Math.min(hidden, layers, heads, kvHeads, headDim, vocab) <= 0) throw new PlannerError("config.json has non-positive core dimensions");
  if (heads % kvHeads !== 0) throw new PlannerError("num_attention_heads must be a multiple of num_key_value_heads");
  const tieRaw = cfg.tie_word_embeddings;
  const tie = tieRaw === undefined || tieRaw === null ? modelType.startsWith("gemma") : Boolean(tieRaw);

  const kvLora = getInt(cfg, ["kv_lora_rank"], 0);
  const attention = kvLora > 0 ? "mla" : "standard";
  const mla = attention === "mla";
  const qLora = mla ? getInt(cfg, ["q_lora_rank"], 0) : 0;
  const ropeDim = mla ? getInt(cfg, ["qk_rope_head_dim"], 0) : 0;
  const nopeDim = mla ? getInt(cfg, ["qk_nope_head_dim"], 0) : 0;
  const vDim = mla ? getInt(cfg, ["v_head_dim"], 0) : 0;
  if (mla && Math.min(ropeDim, nopeDim, vDim) <= 0) throw new PlannerError("MLA config needs qk_rope_head_dim, qk_nope_head_dim and v_head_dim");

  const numExperts = getInt(cfg, ["n_routed_experts", "num_local_experts", "num_experts"], 0);
  let topK = 0, moeInter = 0, nShared = 0, sharedInter = 0, moeLayers;
  if (numExperts > 0) {
    topK = getInt(cfg, ["num_experts_per_tok", "experts_per_token", "moe_topk"]);
    if (!(topK > 0 && topK <= numExperts)) throw new PlannerError("num_experts_per_tok must be between 1 and the number of experts");
    moeInter = getInt(cfg, ["moe_intermediate_size", "intermediate_size"]);
    nShared = getInt(cfg, ["n_shared_experts"], 0);
    sharedInter = getInt(cfg, ["shared_expert_intermediate_size"], 0);
    moeLayers = moeLayerFlags(cfg, layers);
  } else {
    moeLayers = range(layers).map(() => false);
  }
  const hasDense = !moeLayers.every(Boolean);
  const inter = getInt(cfg, ["intermediate_size", "ffn_dim"], hasDense ? null : 0);
  const sliding = layerFlagsSliding(cfg, modelType, layers);
  const window = sliding.some(Boolean) ? getInt(cfg, ["sliding_window"], 0) : 0;
  const attentionBias = Boolean(cfg.attention_bias ?? false);
  return {
    name, modelType, hiddenSize: hidden, numLayers: layers, numHeads: heads, numKvHeads: kvHeads, headDim,
    intermediateSize: inter, vocabSize: vocab, tieWordEmbeddings: tie, maxPositionEmbeddings: maxPos, attention,
    qLoraRank: qLora, kvLoraRank: kvLora, qkRopeHeadDim: ropeDim, qkNopeHeadDim: nopeDim, vHeadDim: vDim,
    slidingWindow: window, slidingLayers: sliding, numExperts, expertsPerToken: topK, moeIntermediateSize: moeInter,
    numSharedExperts: nShared, sharedExpertIntermediateSize: sharedInter, moeLayers,
    qkvBias: attentionBias || QKV_BIAS_TYPES.has(modelType), oBias: attentionBias,
    qkNorm: QK_NORM_TYPES.has(modelType), normsPerLayer: FOUR_NORM_TYPES.has(modelType) ? 4 : 2,
  };
}

const count = (flags) => flags.filter(Boolean).length;
export const isMoe = (s) => s.numExperts > 0;
export const numMoeLayers = (s) => count(s.moeLayers);
export const numSlidingLayers = (s) => count(s.slidingLayers);
export const qkHeadDim = (s) => (s.attention === "mla" ? s.qkNopeHeadDim + s.qkRopeHeadDim : s.headDim);
export const valueHeadDim = (s) => (s.attention === "mla" ? s.vHeadDim : s.headDim);

export function attentionLabel(s) {
  let base;
  if (s.attention === "mla") base = "MLA";
  else if (s.numKvHeads === 1) base = "MQA";
  else if (s.numKvHeads < s.numHeads) base = "GQA";
  else base = "MHA";
  const ns = numSlidingLayers(s);
  if (ns === s.numLayers) return `${base} + SWA(${s.slidingWindow})`;
  if (ns) return `${base} + hybrid SWA(${s.slidingWindow}) ${ns}/${s.numLayers}`;
  return base;
}

export function paramBreakdown(s) {
  const h = s.hiddenSize;
  const n = s.numLayers;
  let attnPerLayer, attnOther;
  if (s.attention === "mla") {
    const heads = s.numHeads;
    const qk = s.qkNopeHeadDim + s.qkRopeHeadDim;
    const qProj = s.qLoraRank ? h * s.qLoraRank + s.qLoraRank * heads * qk : h * heads * qk;
    const kvA = h * (s.kvLoraRank + s.qkRopeHeadDim);
    const kvB = s.kvLoraRank * heads * (s.qkNopeHeadDim + s.vHeadDim);
    const oProj = heads * s.vHeadDim * h;
    attnPerLayer = qProj + kvA + kvB + oProj;
    attnOther = s.kvLoraRank + s.qLoraRank;
  } else {
    const qDim = s.numHeads * s.headDim;
    const kvDim = s.numKvHeads * s.headDim;
    attnPerLayer = h * qDim + 2 * h * kvDim + qDim * h;
    attnOther = 0;
    if (s.qkvBias) attnOther += qDim + 2 * kvDim;
    if (s.oBias) attnOther += h;
    if (s.qkNorm) attnOther += 2 * s.headDim;
  }
  const nMoe = numMoeLayers(s);
  const nDense = n - nMoe;
  const perExpert = 3 * h * s.moeIntermediateSize;
  let sharedPerLayer = s.numSharedExperts * perExpert;
  if (s.sharedExpertIntermediateSize) sharedPerLayer += 3 * h * s.sharedExpertIntermediateSize + h;
  const embedding = s.vocabSize * h;
  const p = {
    embedding,
    lmHead: s.tieWordEmbeddings ? 0 : embedding,
    attention: n * attnPerLayer,
    denseMlp: nDense * 3 * h * s.intermediateSize,
    routedExperts: nMoe * s.numExperts * perExpert,
    routedExpertsActive: nMoe * s.expertsPerToken * perExpert,
    sharedExperts: nMoe * sharedPerLayer,
    router: nMoe * s.numExperts * h,
    other: n * (s.normsPerLayer * h + attnOther) + h,
  };
  p.total = p.embedding + p.lmHead + p.attention + p.denseMlp + p.routedExperts + p.sharedExperts + p.router + p.other;
  p.active = p.total - p.routedExperts + p.routedExpertsActive;
  const lmHeadMatmul = p.lmHead === 0 ? p.embedding : p.lmHead;
  p.computeParams = p.active - p.embedding - p.lmHead + lmHeadMatmul;
  return p;
}

export function modelSpec(id) {
  const m = MODELS[id];
  if (!m) throw new PlannerError(`unknown model '${id}'`);
  return specFromHfConfig(m.config, m.id);
}

// ------------------------------------------------------------------ memory.py

export function expertFraction(s, tokens) {
  if (!isMoe(s) || tokens <= 0) return isMoe(s) ? 0.0 : 1.0;
  return 1.0 - (1.0 - s.expertsPerToken / s.numExperts) ** tokens;
}

export function weightBytes(s, quant) {
  const p = paramBreakdown(s);
  const qBytes = bitsPerWeight(quant) / 8;
  const quantized = quant.scope === "linear"
    ? p.attention + p.denseMlp + p.routedExperts + p.sharedExperts
    : p.routedExperts + p.sharedExperts;
  const unquantized = p.total - quantized;
  return {
    total: quantized * qBytes + unquantized * 2,
    embedding: p.embedding * 2.0,
    lmHead: p.lmHead * 2.0,
    routedExperts: p.routedExperts * qBytes,
  };
}

export function decodeRead(w, s, batch) {
  const unread = w.lmHead > 0 ? w.embedding : 0.0;
  return w.total - unread - w.routedExperts + w.routedExperts * expertFraction(s, batch);
}

export function validateTp(s, tp) {
  if (tp < 1) throw new PlannerError("tensor-parallel size must be >= 1");
  if (s.numHeads % tp !== 0) throw new PlannerError(`num_attention_heads=${s.numHeads} is not divisible by tp=${tp}`);
  if (s.attention === "standard") {
    const kv = s.numKvHeads;
    if (kv % tp !== 0 && tp % kv !== 0) throw new PlannerError(`num_key_value_heads=${kv} and tp=${tp}: one must divide the other`);
  }
}

export function kvElementsPerTokenPerLayer(s, tp = 1) {
  if (s.attention === "mla") return s.kvLoraRank + s.qkRopeHeadDim;
  const kvPerRank = s.numKvHeads >= tp ? Math.floor(s.numKvHeads / tp) : 1;
  return 2 * kvPerRank * s.headDim;
}

export function kvBytesPerToken(s, kvBytes, tp = 1) {
  return s.numLayers * kvElementsPerTokenPerLayer(s, tp) * kvBytes;
}

export function kvBytesForContext(s, tokens, kvBytes, tp = 1) {
  const perLayer = kvElementsPerTokenPerLayer(s, tp) * kvBytes;
  const nSliding = numSlidingLayers(s);
  const nFull = s.numLayers - nSliding;
  const kept = nSliding ? Math.min(tokens, s.slidingWindow) : 0.0;
  return perLayer * (nFull * tokens + nSliding * kept);
}

export function kvBytesPerSequence(s, ctx, kvBytes, tp, blockSize) {
  const perLayer = kvElementsPerTokenPerLayer(s, tp) * kvBytes;
  const blocksFull = Math.ceil(ctx / blockSize);
  const nSliding = numSlidingLayers(s);
  const nFull = s.numLayers - nSliding;
  const blocksSliding = nSliding ? Math.min(blocksFull, Math.ceil(s.slidingWindow / blockSize) + 1) : 0;
  return perLayer * blockSize * (nFull * blocksFull + nSliding * blocksSliding);
}

export function vllmAssumptions(over = {}) {
  const a = {
    gpuMemoryUtilization: 0.9, blockSize: 16, maxNumSeqs: 256, maxNumBatchedTokens: 8192,
    cudaGraphGib: 0.5, nonTorchGib: 0.5, ...over,
  };
  if (!(a.gpuMemoryUtilization > 0 && a.gpuMemoryUtilization <= 1)) throw new PlannerError("gpu_memory_utilization must be in (0, 1]");
  if (a.blockSize < 1 || a.maxNumSeqs < 1 || a.maxNumBatchedTokens < 1) throw new PlannerError("block_size, max_num_seqs and max_num_batched_tokens must be >= 1");
  return a;
}

export function activationPeakBytes(s, tp, a) {
  const attnWidth = s.attention === "mla"
    ? s.numHeads * (qkHeadDim(s) + valueHeadDim(s))
    : (s.numHeads + 2 * s.numKvHeads) * s.headDim;
  let moeWidth = s.expertsPerToken * s.moeIntermediateSize;
  moeWidth += s.numSharedExperts * s.moeIntermediateSize + s.sharedExpertIntermediateSize;
  const denseWidth = numMoeLayers(s) < s.numLayers ? s.intermediateSize : 0;
  const ffnWidth = Math.max(denseWidth, moeWidth);
  const perToken = ACT_BYTES * (2 * s.hiddenSize + (attnWidth + 2 * ffnWidth) / tp);
  const logits = a.maxNumSeqs * s.vocabSize * LOGIT_BYTES;
  return a.maxNumBatchedTokens * perToken + logits;
}

export const gpuMemoryBytes = (g) => g.memory_gib * GIB;
export const gpuBandwidth = (g) => g.bandwidth_gbps * 1e9;
export function peakFlops(g, compute) {
  if (compute === "fp8" && g.fp8_tflops !== null) return g.fp8_tflops * 1e12;
  return g.bf16_tflops * 1e12;
}

export function planMemory(s, gpu, quant, kvBytes, tp, ctx, a) {
  validateTp(s, tp);
  if (ctx < 1) throw new PlannerError("context length must be >= 1");
  const warnings = [];
  if (s.maxPositionEmbeddings && ctx > s.maxPositionEmbeddings) warnings.push(`ctx ${ctx} exceeds the model's max_position_embeddings ${s.maxPositionEmbeddings}`);
  // bf16_supported doubles as "compute capability >= 8.0" (Ampere+): only pre-Ampere parts lack BF16.
  if ((quant.name === "fp8" || quant.name === "mxfp4") && !gpu.bf16_supported) warnings.push(`${gpu.id} is pre-Ampere: vLLM's ${quant.name} kernels need compute capability 8.0+, so this configuration will not load; use awq/gptq or fp16`);
  else if (quant.compute === "fp8" && gpu.fp8_tflops === null) warnings.push(`${gpu.id} has no FP8 tensor cores: vLLM runs FP8 weight-only (W8A16), modeled at FP16 peak`);
  if (quant.scope === "experts" && !isMoe(s)) warnings.push(`${quant.name} applies to MoE expert weights only; this model is dense, so weights stay 16-bit`);
  if (quant.name === "bf16" && !gpu.bf16_supported) warnings.push(`${gpu.id} does not support BF16; weights load as FP16 (same size)`);
  const total = gpuMemoryBytes(gpu);
  const weights = weightBytes(s, quant).total / tp;
  const activation = activationPeakBytes(s, tp, a);
  const cudaGraph = a.cudaGraphGib * GIB;
  const nonTorch = a.nonTorchGib * GIB;
  const pool = a.gpuMemoryUtilization * total - weights - activation - cudaGraph - nonTorch;
  const perToken = kvBytesPerToken(s, kvBytes, tp);
  const perSeq = kvBytesPerSequence(s, ctx, kvBytes, tp, a.blockSize);
  let cacheTokens = 0, maxSeqs = 0;
  if (pool > 0) {
    cacheTokens = Math.floor(pool / (a.blockSize * perToken)) * a.blockSize;
    maxSeqs = Math.floor(pool / perSeq);
  }
  if (pool <= 0) warnings.push("weights and overheads exceed the memory budget: increase tp, quantize, or pick a larger GPU");
  else if (maxSeqs < 1) warnings.push(`KV pool cannot hold one ${ctx}-token sequence: lower ctx or use an fp8 KV cache`);
  return {
    gpuTotalBytes: total, reservedBytes: (1 - a.gpuMemoryUtilization) * total, weightsBytes: weights,
    activationBytes: activation, cudaGraphBytes: cudaGraph, nonTorchBytes: nonTorch, kvPoolBytes: pool,
    kvBytesPerToken: perToken, kvBytesPerSeq: perSeq, kvCacheTokens: cacheTokens, maxConcurrentSeqs: maxSeqs,
    ctx, tp, warnings, fits: maxSeqs >= 1,
  };
}

export function kvUsedBytes(mem, concurrency) {
  return Math.min(concurrency, Math.max(mem.maxConcurrentSeqs, 0)) * mem.kvBytesPerSeq;
}

// -------------------------------------------------------------------- perf.py

export function deployment(spec, gpu, quant, kvBytes, tp = 1, vllm = vllmAssumptions()) {
  validateTp(spec, tp);
  return { spec, gpu, quant, kvBytes, tp, vllm, weights: weightBytes(spec, quant) };
}

export function efficiency(mfu = DEFAULT_MFU, mbu = DEFAULT_MBU) {
  if (!(mfu > 0 && mfu <= 1 && mbu > 0 && mbu <= 1)) throw new PlannerError("MFU and MBU must be in (0, 1]");
  return { mfu, mbu };
}

const memoryOf = (dep, ctx) => planMemory(dep.spec, dep.gpu, dep.quant, dep.kvBytes, dep.tp, ctx, dep.vllm);
const attnFlopsPerScore = (s) => 2 * s.numHeads * (qkHeadDim(s) + valueHeadDim(s));

function causalPairs(tokens, window) {
  if (window <= 0 || tokens <= window) return tokens * (tokens + 1) / 2;
  return window * (window + 1) / 2 + (tokens - window) * window;
}

export function prefillFlops(s, prompt) {
  const nSliding = numSlidingLayers(s);
  const nFull = s.numLayers - nSliding;
  const pairs = nFull * causalPairs(prompt, 0) + nSliding * causalPairs(prompt, s.slidingWindow);
  return 2.0 * paramBreakdown(s).computeParams * prompt + attnFlopsPerScore(s) * pairs;
}

export function decodeFlopsPerToken(s, context) {
  const nSliding = numSlidingLayers(s);
  const nFull = s.numLayers - nSliding;
  const kept = nSliding ? Math.min(context, s.slidingWindow) : 0.0;
  const pairs = nFull * context + nSliding * kept;
  return 2.0 * paramBreakdown(s).computeParams + attnFlopsPerScore(s) * pairs;
}

const step = (compute, memory) => ({ seconds: Math.max(compute, memory), computeS: compute, memoryS: memory, bound: compute >= memory ? "compute" : "memory" });

export function prefillTime(dep, prompt, eff) {
  const flops = prefillFlops(dep.spec, prompt) / dep.tp;
  const weightsRead = decodeRead(dep.weights, dep.spec, prompt) / dep.tp;
  const kvWrite = kvBytesForContext(dep.spec, prompt, dep.kvBytes, dep.tp);
  const compute = flops / (peakFlops(dep.gpu, dep.quant.compute) * eff.mfu);
  const memory = (weightsRead + kvWrite) / (gpuBandwidth(dep.gpu) * eff.mbu);
  return step(compute, memory);
}

export function decodeStepTime(dep, batch, context, eff) {
  const flops = batch * decodeFlopsPerToken(dep.spec, context) / dep.tp;
  const weightsRead = decodeRead(dep.weights, dep.spec, batch) / dep.tp;
  const kvRead = batch * kvBytesForContext(dep.spec, context, dep.kvBytes, dep.tp);
  const compute = flops / (peakFlops(dep.gpu, dep.quant.compute) * eff.mfu);
  const memory = (weightsRead + kvRead) / (gpuBandwidth(dep.gpu) * eff.mbu);
  return step(compute, memory);
}

export function perfPoint(dep, prompt, output, concurrency, eff = efficiency()) {
  if (prompt < 1 || output < 1 || concurrency < 1) throw new PlannerError("prompt, output and concurrency must all be >= 1");
  const pre = prefillTime(dep, prompt, eff);
  const avgContext = prompt + output / 2;
  const dec = decodeStepTime(dep, concurrency, avgContext, eff);
  const roundS = concurrency * pre.seconds + output * dec.seconds;
  const rho = (concurrency - 1) * pre.seconds / roundS;
  const wait = rho * pre.seconds / (2 * (1 - rho));
  const itl = dec.seconds + (concurrency - 1) * pre.seconds / output;
  return {
    concurrency, promptTokens: prompt, outputTokens: output, prefill: pre, decode: dec,
    ttftS: pre.seconds + wait, itlS: itl, roundS,
    perUserTokensPerS: 1.0 / itl,
    outputTokensPerS: concurrency * output / roundS,
    totalTokensPerS: concurrency * (prompt + output) / roundS,
    requestsPerS: concurrency / roundS,
  };
}

export function costPerMillion(usdPerGpuHour, gpus, tokensPerS) {
  if (usdPerGpuHour < 0) throw new PlannerError("price must be >= 0");
  if (tokensPerS <= 0) return Infinity;
  return usdPerGpuHour * gpus / (tokensPerS * 3600.0) * 1e6;
}

// --------------------------------------------------------------------- slo.py

export function solveSlo(dep, prompt, output, target, eff) {
  const mem = memoryOf(dep, prompt + output);
  const kvCap = Math.max(mem.maxConcurrentSeqs, 0);
  const cap = Math.min(kvCap, dep.vllm.maxNumSeqs);
  if (cap < 1) return { maxConcurrency: 0, limitedBy: "fit", point: null, memoryCap: cap, gpusPerReplica: dep.tp };
  let best = null;
  let limitedBy = kvCap <= dep.vllm.maxNumSeqs ? "kv_memory" : "max_num_seqs";
  for (let c = 1; c <= cap; c++) {
    const point = perfPoint(dep, prompt, output, c, eff);
    if (point.ttftS * 1e3 > target.ttftMs) { limitedBy = "ttft"; break; }
    if (point.itlS * 1e3 > target.itlMs) { limitedBy = "itl"; break; }
    best = point;
  }
  return { maxConcurrency: best ? best.concurrency : 0, limitedBy, point: best, memoryCap: cap, gpusPerReplica: dep.tp };
}

// ------------------------------------------------------------------ deploy.py

const PLAIN = /^[A-Za-z_/][A-Za-z0-9_./-]*$/;
const RESERVED = new Set(["true", "false", "yes", "no", "on", "off", "null", "y", "n", "~"]);

function yamlScalar(v) {
  if (v === null || v === undefined) return "null";
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "number") {
    if (!Number.isInteger(v)) throw new TypeError(`unsupported YAML value: ${v}`);
    return String(v);
  }
  if (PLAIN.test(v) && !RESERVED.has(v.toLowerCase())) return v;
  return JSON.stringify(v);
}

const isScalar = (v) => v === null || v === undefined || ["string", "number", "boolean"].includes(typeof v);

function yamlEmit(value, indent, lines) {
  const pad = " ".repeat(indent);
  if (Array.isArray(value)) {
    for (const item of value) {
      if (isScalar(item)) lines.push(`${pad}- ${yamlScalar(item)}`);
      else {
        const sub = [];
        yamlEmit(item, indent + 2, sub);
        lines.push(`${pad}- ${sub[0].slice(indent + 2)}`);
        lines.push(...sub.slice(1));
      }
    }
    return;
  }
  if (typeof value === "object") {
    for (const [key, item] of Object.entries(value)) {
      if (isScalar(item)) lines.push(`${pad}${yamlScalar(key)}: ${yamlScalar(item)}`);
      else if (Array.isArray(item) ? item.length === 0 : Object.keys(item).length === 0) {
        lines.push(`${pad}${yamlScalar(key)}: ${Array.isArray(item) ? "[]" : "{}"}`);
      } else {
        lines.push(`${pad}${yamlScalar(key)}:`);
        yamlEmit(item, indent + 2, lines);
      }
    }
    return;
  }
  throw new TypeError(`unsupported YAML value: ${value}`);
}

export function yamlDump(doc) {
  const lines = [];
  yamlEmit(doc, 0, lines);
  return lines.join("\n") + "\n";
}

export function yamlDumpAll(docs, header = []) {
  return header.map((l) => `# ${l}\n`).join("") + docs.map(yamlDump).join("---\n");
}

export function deployOptions(over = {}) {
  const o = {
    image: "vllm/vllm-openai:latest", platform: "kubernetes", namespace: null, replicas: 1, port: 8000,
    modelCachePvc: null, hfTokenSecret: "hf-token", migProfile: null, ...over,
  };
  if (o.replicas < 1) throw new PlannerError("replicas must be >= 1");
  if (!(o.port > 0 && o.port < 65536)) throw new PlannerError("port must be in 1..65535");
  if (o.platform !== "kubernetes" && o.platform !== "openshift") throw new PlannerError("platform must be 'kubernetes' or 'openshift'");
  return o;
}

export function resourceName(modelId) {
  const base = modelId.toLowerCase().replace(/[^a-z0-9-]+/g, "-").replace(/^-+|-+$/g, "");
  return ("vllm-" + base).slice(0, 63).replace(/-+$/, "");
}

export const formatFloat = (v) => String(v);

export function vllmArgs(dep, modelRef, servedName, ctx, maxNumSeqs, port) {
  const args = [
    modelRef, "--served-model-name", servedName, "--tensor-parallel-size", String(dep.tp),
    "--max-model-len", String(ctx), "--gpu-memory-utilization", formatFloat(dep.vllm.gpuMemoryUtilization),
    "--max-num-seqs", String(maxNumSeqs), "--max-num-batched-tokens", String(dep.vllm.maxNumBatchedTokens),
  ];
  if (dep.kvBytes === 1) args.push("--kv-cache-dtype", "fp8");
  if (dep.quant.name === "fp8") args.push("--quantization", "fp8");
  if (!dep.gpu.bf16_supported) args.push("--dtype", "half");
  args.push("--port", String(port));
  return args;
}

export function vllmCommand(args) {
  const lines = ["vllm serve " + args[0]];
  for (let i = 1; i < args.length; i += 2) lines.push(`${args[i]} ${args[i + 1]}`);
  return lines.join(" \\\n  ") + "\n";
}

export function deploymentNotes(dep) {
  const notes = [];
  if (["awq", "gptq", "int8"].includes(dep.quant.name)) {
    notes.push(`Point the model argument at a pre-quantized ${dep.quant.name.toUpperCase()} checkpoint; vLLM detects the method from its quantization_config.`);
  }
  if (dep.quant.name === "fp8") notes.push("--quantization fp8 quantizes BF16 weights at load time; drop it for an FP8 checkpoint.");
  if (dep.quant.name === "mxfp4") notes.push("MXFP4 is the native format of the gpt-oss checkpoints; no --quantization flag is needed.");
  if (dep.gpu.k8s_resource === "amd.com/gpu") notes.push("AMD GPUs need a ROCm build of vLLM: replace the image with a ROCm vLLM image.");
  if (dep.tp > 1) notes.push("Tensor parallelism uses NCCL over /dev/shm; the manifest mounts a memory-backed volume.");
  return notes;
}

export function k8sManifests(dep, modelRef, servedName, ctx, maxNumSeqs, opts) {
  const name = resourceName(servedName);
  const labels = {
    "app.kubernetes.io/name": name,
    "app.kubernetes.io/component": "inference-server",
    "app.kubernetes.io/managed-by": "llm-capacity-planner",
  };
  const metadata = { name };
  if (opts.namespace) metadata.namespace = opts.namespace;
  metadata.labels = labels;
  let gpuResource;
  if (opts.migProfile) {
    if (dep.tp !== 1) throw new PlannerError("MIG slices cannot be combined with tensor parallelism");
    gpuResource = `nvidia.com/mig-${opts.migProfile}`;
  } else gpuResource = dep.gpu.k8s_resource;
  const gpuCount = opts.migProfile ? 1 : dep.tp;
  const hostMem = `${Math.ceil(dep.weights.total / GIB) + 8}Gi`;
  const cpu = String(4 * dep.tp);
  const shm = `${Math.max(2, 4 * dep.tp)}Gi`;
  const podSecurity = opts.platform === "kubernetes"
    ? { runAsNonRoot: true, runAsUser: 1000, runAsGroup: 1000, fsGroup: 1000, seccompProfile: { type: "RuntimeDefault" } }
    : { runAsNonRoot: true, seccompProfile: { type: "RuntimeDefault" } };
  const probe = () => ({ httpGet: { path: "/health", port: "http" } });
  const cacheVolume = opts.modelCachePvc
    ? { name: "model-cache", persistentVolumeClaim: { claimName: opts.modelCachePvc } }
    : { name: "model-cache", emptyDir: {} };
  const podSpec = {};
  if (dep.gpu.k8s_product_label && dep.gpu.k8s_resource === "nvidia.com/gpu") {
    podSpec.nodeSelector = { "nvidia.com/gpu.product": dep.gpu.k8s_product_label };
  }
  podSpec.tolerations = [{ key: dep.gpu.k8s_resource, operator: "Exists", effect: "NoSchedule" }];
  podSpec.securityContext = podSecurity;
  podSpec.terminationGracePeriodSeconds = 60;
  podSpec.containers = [{
    name: "vllm",
    image: opts.image,
    command: ["vllm", "serve"],
    args: vllmArgs(dep, modelRef, servedName, ctx, maxNumSeqs, opts.port),
    ports: [{ name: "http", containerPort: opts.port, protocol: "TCP" }],
    env: [
      { name: "HOME", value: "/tmp" },
      { name: "HF_HOME", value: "/models/hf-cache" },
      { name: "VLLM_NO_USAGE_STATS", value: "1" },
      { name: "DO_NOT_TRACK", value: "1" },
      { name: "HF_TOKEN", valueFrom: { secretKeyRef: { name: opts.hfTokenSecret, key: "token", optional: true } } },
    ],
    resources: {
      requests: { cpu, memory: hostMem, [gpuResource]: gpuCount },
      limits: { memory: hostMem, [gpuResource]: gpuCount },
    },
    securityContext: { allowPrivilegeEscalation: false, capabilities: { drop: ["ALL"] } },
    startupProbe: { ...probe(), periodSeconds: 10, failureThreshold: 180 },
    readinessProbe: { ...probe(), periodSeconds: 10, failureThreshold: 3 },
    livenessProbe: { ...probe(), periodSeconds: 30, timeoutSeconds: 5, failureThreshold: 3 },
    volumeMounts: [{ name: "dshm", mountPath: "/dev/shm" }, { name: "model-cache", mountPath: "/models" }],
  }];
  podSpec.volumes = [{ name: "dshm", emptyDir: { medium: "Memory", sizeLimit: shm } }, cacheVolume];
  const deploymentDoc = {
    apiVersion: "apps/v1",
    kind: "Deployment",
    metadata: {
      ...metadata,
      annotations: {
        "capacity-planner/gpu": dep.gpu.id,
        "capacity-planner/max-model-len": String(ctx),
        "capacity-planner/max-num-seqs": String(maxNumSeqs),
      },
    },
    spec: {
      replicas: opts.replicas,
      strategy: { type: "RollingUpdate", rollingUpdate: { maxSurge: 0, maxUnavailable: 1 } },
      selector: { matchLabels: { "app.kubernetes.io/name": name } },
      template: { metadata: { labels }, spec: podSpec },
    },
  };
  const service = {
    apiVersion: "v1",
    kind: "Service",
    metadata,
    spec: {
      type: "ClusterIP",
      selector: { "app.kubernetes.io/name": name },
      ports: [{ name: "http", port: opts.port, targetPort: "http", protocol: "TCP" }],
    },
  };
  return [deploymentDoc, service];
}

export function k8sYaml(dep, modelRef, servedName, ctx, maxNumSeqs, opts) {
  const header = [
    `Generated by llm-capacity-planner for ${servedName} on ${dep.tp}x ${dep.gpu.id} (${dep.quant.name}).`,
    "Review before applying: pin the image to a tested version or digest and size the model cache.",
  ];
  return yamlDumpAll(k8sManifests(dep, modelRef, servedName, ctx, maxNumSeqs, opts), header);
}

export function migSlice(gpu, profile) {
  const memFrac = profile.memory_eighths / 8;
  const smFrac = profile.compute_sevenths / 7;
  return {
    ...gpu,
    id: `${gpu.id}/${profile.name}`,
    memory_gib: gpu.memory_gib * memFrac,
    bandwidth_gbps: gpu.bandwidth_gbps * memFrac,
    bf16_tflops: gpu.bf16_tflops * smFrac,
    fp8_tflops: gpu.fp8_tflops === null ? null : gpu.fp8_tflops * smFrac,
    k8s_resource: `nvidia.com/mig-${profile.name}`,
    mig_profiles: [],
  };
}

export function sharingOptions(dep, ctx) {
  if (dep.tp !== 1) return [];
  const out = [];
  const gpu = dep.gpu;
  const profiles = [...gpu.mig_profiles].sort((a, b) => a.memory_eighths - b.memory_eighths || a.compute_sevenths - b.compute_sevenths);
  for (const profile of profiles) {
    const mem = planMemory(dep.spec, migSlice(gpu, profile), dep.quant, dep.kvBytes, 1, ctx, dep.vllm);
    if (mem.fits) {
      out.push({
        kind: "mig", profile: profile.name, maxConcurrentSeqs: mem.maxConcurrentSeqs,
        note: `Fits a MIG ${profile.name} slice (${profile.compute_sevenths}/7 SMs) with up to ${mem.maxConcurrentSeqs} concurrent ${ctx}-token sequences; request nvidia.com/mig-${profile.name} (GPU operator MIG strategy 'mixed').`,
      });
      break;
    }
  }
  if (gpu.mig_profiles.length === 0) {
    const full = planMemory(dep.spec, gpu, dep.quant, dep.kvBytes, 1, ctx, dep.vllm);
    const oneSeq = full.weightsBytes + full.kvBytesPerSeq + full.activationBytes;
    if (full.fits && oneSeq < 0.5 * gpuMemoryBytes(gpu)) {
      out.push({
        kind: "time-slicing", profile: "2-way", maxConcurrentSeqs: 0,
        note: `${gpu.id} has no MIG. The model needs ${(oneSeq / GIB).toFixed(1)} GiB for one sequence, so two replicas could share a GPU via time-slicing, each with --gpu-memory-utilization <= 0.45. Time-slicing gives no memory or fault isolation.`,
      });
    }
  }
  return out;
}

// ----------------------------------------------------------------- planner.py

export function plan({
  model, spec: specIn = null, gpu = "H100-SXM", tp = 1, quant = "bf16", kvDtype = "auto", ctx = null,
  promptTokens = 1024, outputTokens = 256, concurrency = null, ttftMs = null, itlMs = null,
  mfu = DEFAULT_MFU, mbu = DEFAULT_MBU, vllm = {},
}) {
  const spec = specIn || modelSpec(model);
  const bundled = MODELS[spec.name];
  const modelRef = bundled ? bundled.hf_repo : spec.name;
  const dep = deployment(spec, getGpu(gpu), getQuant(quant), kvDtypeBytes(kvDtype), tp, vllmAssumptions(vllm));
  const eff = efficiency(mfu, mbu);
  const maxLen = ctx !== null ? ctx : promptTokens + outputTokens;
  if (promptTokens + outputTokens > maxLen) throw new PlannerError("prompt_tokens + output_tokens exceeds ctx (max-model-len)");
  const memory = memoryOf(dep, maxLen);
  let target = null, slo = null;
  if (ttftMs !== null || itlMs !== null) {
    target = { ttftMs: ttftMs || Infinity, itlMs: itlMs || Infinity };
    if (!(target.ttftMs > 0 && target.itlMs > 0)) throw new PlannerError("SLO targets must be > 0 ms");
    slo = solveSlo(dep, promptTokens, outputTokens, target, eff);
  }
  let conc = concurrency;
  if (conc === null) conc = slo !== null && slo.maxConcurrency > 0 ? slo.maxConcurrency : 1;
  const perf = memory.fits ? perfPoint(dep, promptTokens, outputTokens, conc, eff) : null;
  const workloadMem = memoryOf(dep, promptTokens + outputTokens);
  const workloadCap = Math.min(Math.max(workloadMem.maxConcurrentSeqs, 1), dep.vllm.maxNumSeqs);
  const maxNumSeqs = slo !== null && slo.maxConcurrency > 0 ? Math.min(workloadCap, slo.maxConcurrency) : workloadCap;
  const p = {
    deployment: dep, modelRef, ctx: maxLen, promptTokens, outputTokens, efficiency: eff, memory, target, slo,
    concurrency: conc, perf, workloadCap, maxNumSeqs, servedName: spec.name,
  };
  p.vllmArgs = (port = 8000) => vllmArgs(dep, modelRef, spec.name, maxLen, maxNumSeqs, port);
  p.vllmCommand = (port = 8000) => vllmCommand(p.vllmArgs(port));
  p.k8sYaml = (opts = deployOptions()) => k8sYaml(dep, modelRef, spec.name, maxLen, maxNumSeqs, opts);
  p.notes = () => [...memory.warnings, ...deploymentNotes(dep)];
  p.sharing = () => sharingOptions(dep, maxLen);
  return p;
}

// ------------------------------------------------------------------- fleet.py

export function trafficProfile({ requestsPerS, promptMean, outputMean, promptMax = null, outputMax = null, peakFactor = 1.0 }) {
  if (!(requestsPerS > 0)) throw new PlannerError("requests_per_s must be > 0");
  if (promptMean < 1 || outputMean < 1) throw new PlannerError("token means must be >= 1");
  if (peakFactor < 1) throw new PlannerError("peak_factor must be >= 1");
  const prompt = promptMax || 2 * promptMean;
  const output = outputMax || 2 * outputMean;
  return {
    requestsPerS, promptMean, outputMean, peakFactor,
    peakRequestsPerS: requestsPerS * peakFactor,
    maxModelLen: Math.max(prompt + output, promptMean + outputMean),
  };
}

export function candidateLabel(c) {
  const kv = ["auto", "bf16", "fp16"].includes(c.kvDtype) ? "" : `, kv ${c.kvDtype}`;
  return `${c.tp}x ${c.gpu.id} ${c.quant}${kv}`;
}

const pct0 = (x) => `${(x * 100).toFixed(0)}%`;

export function evaluateCandidate(spec, cand, traffic, target, eff, vllm, minReplicas = 1) {
  const infeasible = (reason, slo = null) => ({
    candidate: cand, feasible: false, slo, replicas: 0, gpus: 0, requestsPerSPerReplica: 0.0,
    usdPerHour: null, usdPerMillionOutput: null, peakUtilization: 0.0, reason,
  });
  let dep;
  try {
    dep = deployment(spec, cand.gpu, getQuant(cand.quant), kvDtypeBytes(cand.kvDtype), cand.tp, vllm);
  } catch (err) {
    if (err instanceof PlannerError) return infeasible(err.message);
    throw err;
  }
  const ctx = traffic.maxModelLen;
  const mem = memoryOf(dep, ctx);
  if (!mem.fits) return infeasible(`does not fit: KV pool cannot hold one ${ctx}-token sequence next to the weights`);
  const slo = solveSlo(dep, traffic.promptMean, traffic.outputMean, target, eff);
  if (slo.point === null) return infeasible(`misses the SLO even with one user (${slo.limitedBy} too high)`, slo);
  const rps = slo.point.requestsPerS;
  const replicas = Math.max(Math.ceil(traffic.peakRequestsPerS / rps), minReplicas);
  const gpus = replicas * cand.tp;
  const utilization = traffic.peakRequestsPerS / (replicas * rps);
  const usdHr = cand.usdPerGpuHour === null ? null : cand.usdPerGpuHour * gpus;
  let usdM = null;
  if (usdHr !== null) {
    const tokensPerHour = traffic.requestsPerS * traffic.outputMean * 3600;
    usdM = usdHr / tokensPerHour * 1e6;
  }
  const reason = `${slo.maxConcurrency} users/replica (limited by ${slo.limitedBy}) -> ${rps.toFixed(2)} req/s per replica; `
    + `${replicas} replica(s) for ${traffic.peakRequestsPerS.toFixed(2)} req/s peak = ${gpus} GPU(s), `
    + `${pct0(utilization)} busy at peak`;
  return {
    candidate: cand, feasible: true, slo, replicas, gpus, requestsPerSPerReplica: rps, usdPerHour: usdHr,
    usdPerMillionOutput: usdM, peakUtilization: utilization, reason,
    usdPerMonth: usdHr === null ? null : usdHr * HOURS_PER_MONTH,
  };
}

export function planFleet(spec, candidates, traffic, target, eff = efficiency(), vllm = vllmAssumptions(), minReplicas = 1) {
  if (!candidates.length) throw new PlannerError("no candidate configurations given");
  if (minReplicas < 1) throw new PlannerError("min_replicas must be >= 1");
  const options = candidates.map((c) => evaluateCandidate(spec, c, traffic, target, eff, vllm, minReplicas));
  const feasible = options.filter((o) => o.feasible);
  const allPriced = feasible.length > 0 && feasible.every((o) => o.usdPerHour !== null);
  const key = (o) => {
    if (!o.feasible) return [1, 0.0, 0];
    const cost = allPriced && o.usdPerHour !== null ? o.usdPerHour : o.gpus;
    return [0, cost, o.gpus];
  };
  options.sort((a, b) => {
    const ka = key(a), kb = key(b);
    for (let i = 0; i < 3; i++) if (ka[i] !== kb[i]) return ka[i] < kb[i] ? -1 : 1;
    return 0;
  });
  let recommendation;
  if (!feasible.length) {
    recommendation = "No candidate meets the SLO. Relax the targets, quantize, or add larger GPUs.";
  } else {
    const best = options[0];
    const basis = allPriced ? "lowest $/hour" : "fewest GPUs (add prices to rank by cost)";
    recommendation = `Recommended: ${candidateLabel(best.candidate)} x ${best.replicas} replica(s) - ${basis}. ${best.reason}.`;
    if (feasible.length > 1) {
      const runner = options[1];
      if (allPriced && best.usdPerHour !== null && runner.usdPerHour) {
        const saving = 1 - best.usdPerHour / runner.usdPerHour;
        if (saving < 0.005) {
          recommendation += ` Same $/hour as ${candidateLabel(runner.candidate)}; preferred for needing fewer GPUs (${best.gpus} vs ${runner.gpus}).`;
        } else {
          recommendation += ` ${pct0(saving)} cheaper than ${candidateLabel(runner.candidate)} (${runner.gpus} GPUs).`;
        }
      } else {
        recommendation += ` Runner-up: ${candidateLabel(runner.candidate)} with ${runner.gpus} GPU(s).`;
      }
    }
  }
  return { traffic, target, options, recommendation };
}
