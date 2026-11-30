// UI for the static calculator. All math lives in planner.js (a port of the Python package).
import * as P from "./planner.js";

const $ = (id) => document.getElementById(id);
const GIB = P.GIB;
const state = { tab: "plan", plan: null, cmp: [], cands: [] };

// ----------------------------------------------------------------- formatting

const nf = (d = 0) => new Intl.NumberFormat("en-US", { maximumFractionDigits: d, minimumFractionDigits: d });
const fmtGiB = (b) => `${nf(2).format(b / GIB)} GiB`;
const fmtInt = (n) => nf(0).format(n);
const fmtMs = (s) => (s * 1e3 >= 100 ? nf(0).format(s * 1e3) : nf(1).format(s * 1e3));
const fmtUsd = (x) => (x === null || x === undefined || !Number.isFinite(x) ? "-" : `$${nf(x < 1 ? 3 : 2).format(x)}`);
const fmtParams = (n) => (n >= 1e9 ? `${nf(2).format(n / 1e9)} B` : `${nf(1).format(n / 1e6)} M`);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

const num = (id, fallback) => {
  const v = parseFloat($(id).value);
  return Number.isFinite(v) ? v : fallback;
};
const int = (id, fallback) => Math.round(num(id, fallback));

// --------------------------------------------------------------------- inputs

function currentSpec() {
  const id = $("model").value;
  if (id !== "custom") return P.modelSpec(id);
  const text = $("custom-config").value.trim();
  if (!text) throw new P.PlannerError("Paste a config.json to use a custom model.");
  let cfg;
  try {
    cfg = JSON.parse(text);
  } catch (err) {
    throw new P.PlannerError(`config.json is not valid JSON: ${err.message}`);
  }
  return P.specFromHfConfig(cfg, "custom");
}

function common() {
  return {
    promptTokens: Math.max(1, int("prompt", 1024)),
    outputTokens: Math.max(1, int("output", 256)),
    ttftMs: num("ttft", 1000),
    itlMs: num("itl", 50),
    mfu: num("mfu", P.DEFAULT_MFU),
    mbu: num("mbu", P.DEFAULT_MBU),
    vllm: { gpuMemoryUtilization: num("util", 0.9), maxNumSeqs: Math.max(1, int("seqs", 256)) },
  };
}

function gpuOptions(selected) {
  return Object.values(P.gpuCatalog())
    .map((g) => `<option value="${esc(g.id)}"${g.id === selected ? " selected" : ""}>${esc(g.id)}</option>`)
    .join("");
}
const QUANTS = ["bf16", "fp16", "fp8", "int8", "awq", "gptq", "mxfp4"];
const quantOptions = (sel) => QUANTS.map((q) => `<option${q === sel ? " selected" : ""}>${q}</option>`).join("");
const kvOptions = (sel) => ["auto", "fp8"].map((k) => `<option value="${k}"${k === sel ? " selected" : ""}>${k === "auto" ? "16-bit" : "FP8"}</option>`).join("");
const tpOptions = (sel) => [1, 2, 4, 8].map((t) => `<option${t === sel ? " selected" : ""}>${t}</option>`).join("");

// ----------------------------------------------------------------------- plan

const SEGMENTS = [
  ["weights", "Weights", "--seg-weights"],
  ["kv", "KV cache in use (avg)", "--seg-kv"],
  ["act", "Activations (est.)", "--seg-act"],
  ["runtime", "CUDA graphs + runtime", "--seg-runtime"],
  ["free", "Free KV pool", "--seg-free"],
  ["reserved", "Reserved (1 - utilization)", "--seg-reserved"],
  ["over", "Over budget", "--seg-over"],
];

function kpi(label, value, sub = "") {
  return `<div class="kpi"><div class="k">${esc(label)}</div><div class="v">${esc(value)}</div>${sub ? `<div class="s">${esc(sub)}</div>` : ""}</div>`;
}

function renderPlan() {
  const verdict = $("verdict");
  let p;
  try {
    const c = common();
    const conc = int("conc", 0);
    p = P.plan({
      spec: currentSpec(),
      gpu: $("gpu").value,
      tp: int("tp", 1),
      quant: $("quant").value,
      kvDtype: $("kv").value,
      ctx: Math.max(1, int("ctx", 8192)),
      concurrency: conc > 0 ? conc : null,
      ...c,
    });
  } catch (err) {
    state.plan = null;
    verdict.className = "verdict bad";
    verdict.innerHTML = `<span class="badge">INPUT ERROR</span><span>${esc(err.message)}</span>`;
    for (const id of ["membar", "legend", "kpis", "notes", "assumptions"]) $(id).innerHTML = "";
    $("vllm-cmd").textContent = "";
    $("yaml-preview").textContent = "";
    return;
  }
  state.plan = p;
  const dep = p.deployment;
  const m = p.memory;
  const spec = dep.spec;
  const pb = P.paramBreakdown(spec);
  $("model-info").textContent = `${P.attentionLabel(spec)} · ${fmtParams(pb.total)} params${P.isMoe(spec) ? ` (${fmtParams(pb.active)} active)` : ""} · max ${fmtInt(spec.maxPositionEmbeddings)} tokens`;

  const title = `${spec.name} on ${dep.tp}x ${dep.gpu.id} · ${dep.quant.name} weights · ${dep.kvBytes === 1 ? "FP8" : "16-bit"} KV`;
  if (m.fits) {
    verdict.className = "verdict ok";
    const cap = Math.min(m.maxConcurrentSeqs, dep.vllm.maxNumSeqs);
    verdict.innerHTML = `<span class="badge">FITS</span><span class="title">${esc(title)}</span><span class="muted">${fmtInt(cap)} concurrent ${fmtInt(p.ctx)}-token sequences per replica</span>`;
  } else {
    verdict.className = "verdict bad";
    verdict.innerHTML = `<span class="badge">DOES NOT FIT</span><span class="title">${esc(title)}</span><span class="muted">${esc(m.warnings[m.warnings.length - 1] || "")}</span>`;
  }

  // Memory bar.
  const used = m.weightsBytes + m.activationBytes + m.cudaGraphBytes + m.nonTorchBytes;
  // KV actually held at the operating point: each active sequence averages P + O/2 tokens.
  const avgSeq = P.kvBytesPerSequence(spec, Math.ceil(p.promptTokens + p.outputTokens / 2), dep.kvBytes, dep.tp, dep.vllm.blockSize);
  const kvUsed = Math.min(p.concurrency * avgSeq, Math.max(m.kvPoolBytes, 0));
  const seg = {
    weights: m.weightsBytes,
    kv: kvUsed,
    act: m.activationBytes,
    runtime: m.cudaGraphBytes + m.nonTorchBytes,
    free: Math.max(m.kvPoolBytes - kvUsed, 0),
    reserved: m.reservedBytes,
    over: Math.max(used - (m.gpuTotalBytes - m.reservedBytes), 0),
  };
  const scale = m.gpuTotalBytes + seg.over;
  $("membar").innerHTML = SEGMENTS.filter(([k]) => seg[k] > 0)
    .map(([k, label, color]) => `<span style="width:${(100 * seg[k]) / scale}%;background:var(${color})" title="${esc(label)}: ${fmtGiB(seg[k])}"></span>`)
    .join("");
  $("membar").setAttribute("aria-label", SEGMENTS.filter(([k]) => seg[k] > 0).map(([k, label]) => `${label} ${fmtGiB(seg[k])}`).join(", "));
  $("legend").innerHTML = SEGMENTS.filter(([k]) => seg[k] > 0 || k === "kv")
    .map(([k, label, color]) => `<li><i style="background:var(${color})"></i>${esc(label)} <span class="num">${fmtGiB(seg[k])}</span></li>`)
    .join("") + `<li class="muted">of ${fmtGiB(m.gpuTotalBytes)} per GPU</li>`;

  // KPIs.
  const price = num("price", NaN);
  const k = [];
  k.push(kpi("Weights per GPU", fmtGiB(m.weightsBytes), `${fmtGiB(dep.weights.total)} total`));
  k.push(kpi("KV cache per token", `${fmtInt(m.kvBytesPerToken)} B`, "per GPU, all layers"));
  k.push(kpi("KV capacity", `${fmtInt(m.kvCacheTokens)} tok`, "vLLM 'GPU KV cache size'"));
  k.push(kpi(`Max ${fmtInt(p.ctx)}-token seqs`, fmtInt(Math.max(m.maxConcurrentSeqs, 0)), "full-length, per replica"));
  if (p.slo) {
    k.push(kpi("SLO-safe users", fmtInt(p.slo.maxConcurrency), `per replica · limited by ${p.slo.limitedBy}`));
  }
  if (p.perf) {
    const pt = p.perf;
    k.push(kpi("TTFT", `${fmtMs(pt.ttftS)} ms`, `at ${fmtInt(pt.concurrency)} users · prefill ${pt.prefill.bound}-bound`));
    k.push(kpi("ITL", `${fmtMs(pt.itlS)} ms`, `decode ${pt.decode.bound}-bound`));
    k.push(kpi("Per-user speed", `${nf(1).format(pt.perUserTokensPerS)} tok/s`));
    k.push(kpi("Replica throughput", `${fmtInt(pt.outputTokensPerS)} tok/s`, `${nf(2).format(pt.requestsPerS)} req/s output`));
    if (Number.isFinite(price) && price > 0) {
      k.push(kpi("Cost per 1M output tokens", fmtUsd(P.costPerMillion(price, dep.tp, pt.outputTokensPerS)), `$${nf(2).format(price * dep.tp)}/hour per replica`));
    }
  }
  $("kpis").innerHTML = k.join("");

  // Deploy.
  $("vllm-cmd").textContent = p.vllmCommand();
  try {
    $("yaml-preview").textContent = p.k8sYaml(deployOpts());
  } catch (err) {
    $("yaml-preview").textContent = `# ${err.message}`;
  }

  // Notes and assumptions.
  const notes = p.notes().map((n, i) => `<li class="${i < m.warnings.length ? "warn" : ""}">${esc(n)}</li>`);
  for (const s of p.sharing()) notes.push(`<li>${esc(s.note)}</li>`);
  $("notes").innerHTML = notes.join("") || "<li>No warnings.</li>";
  const a = dep.vllm;
  $("assumptions").innerHTML = [
    `Prefill MFU ${p.efficiency.mfu}, decode MBU ${p.efficiency.mbu} (uncalibrated defaults unless you changed them).`,
    `vLLM: gpu-memory-utilization ${a.gpuMemoryUtilization}, block size ${a.blockSize}, max-num-batched-tokens ${a.maxNumBatchedTokens}, CUDA graphs ${a.cudaGraphGib} GiB, non-torch ${a.nonTorchGib} GiB.`,
    `Closed-loop model: ${fmtInt(p.concurrency)} users, ${fmtInt(p.promptTokens)} prompt and ${fmtInt(p.outputTokens)} output tokens each; targets compare with mean latency, not p95.`,
    `GPU figures are dense datasheet peaks (${esc(dep.gpu.name)}); memory treats the vendor GB figure as GiB.`,
  ].map((t) => `<li>${t}</li>`).join("");
}

function deployOpts() {
  return P.deployOptions({
    platform: $("platform").value,
    namespace: $("namespace").value.trim() || null,
    replicas: Math.max(1, int("replicas", 1)),
  });
}

// -------------------------------------------------------------------- compare

const DEFAULT_CMP = [
  { gpu: "H100-SXM", tp: 1, quant: "bf16", kv: "auto", usd: null },
  { gpu: "L40S", tp: 2, quant: "fp8", kv: "fp8", usd: null },
  { gpu: "L4", tp: 4, quant: "awq", kv: "auto", usd: null },
];

function drawCmpEditors() {
  $("cmp-configs").innerHTML = state.cmp.map((c, i) => `
    <div class="cfg" data-i="${i}">
      <div class="row"><div><label for="cg${i}">GPU ${i + 1}</label><select id="cg${i}" data-f="gpu">${gpuOptions(c.gpu)}</select></div>
      <div><label for="ct${i}">TP</label><select id="ct${i}" data-f="tp">${tpOptions(c.tp)}</select></div></div>
      <div class="row"><div><label for="cq${i}">Weights</label><select id="cq${i}" data-f="quant">${quantOptions(c.quant)}</select></div>
      <div><label for="ck${i}">KV</label><select id="ck${i}" data-f="kv">${kvOptions(c.kv)}</select></div></div>
      <label for="cu${i}">USD per GPU-hour <span class="muted">(example)</span></label>
      <input id="cu${i}" data-f="usd" type="number" min="0" step="0.01" value="${c.usd ?? exampleUsd(c.gpu)}">
    </div>`).join("");
}

const exampleUsd = (gpuId) => P.gpuCatalog()[gpuId]?.example_usd_per_hour ?? 1;

function renderCompare() {
  const c = common();
  let spec;
  try {
    spec = currentSpec();
  } catch (err) {
    $("cmp-table").innerHTML = `<tbody><tr><td>${esc(err.message)}</td></tr></tbody>`;
    return;
  }
  const ctx = Math.max(1, int("ctx", 8192));
  const cols = state.cmp.map((cfg) => {
    try {
      return { cfg, p: P.plan({ spec, gpu: cfg.gpu, tp: cfg.tp, quant: cfg.quant, kvDtype: cfg.kv, ctx, ...c }) };
    } catch (err) {
      return { cfg, err: err.message };
    }
  });
  const rows = [
    ["Fits", (x) => (x.p.memory.fits ? '<span class="ok-text">yes</span>' : '<span class="bad-text">no</span>')],
    ["Weights / GPU", (x) => fmtGiB(x.p.memory.weightsBytes)],
    ["KV pool / GPU", (x) => (x.p.memory.kvPoolBytes > 0 ? fmtGiB(x.p.memory.kvPoolBytes) : "-")],
    [`Max ${fmtInt(ctx)}-token seqs`, (x) => fmtInt(Math.max(x.p.memory.maxConcurrentSeqs, 0))],
    ["SLO-safe users / replica", (x) => fmtInt(x.p.slo.maxConcurrency)],
    ["Limited by", (x) => x.p.slo.limitedBy],
    ["TTFT ms", (x) => (x.p.slo.point ? fmtMs(x.p.slo.point.ttftS) : "-")],
    ["ITL ms", (x) => (x.p.slo.point ? fmtMs(x.p.slo.point.itlS) : "-")],
    ["Output tok/s / replica", (x) => (x.p.slo.point ? fmtInt(x.p.slo.point.outputTokensPerS) : "-")],
    ["$ / hour / replica", (x) => fmtUsd((x.cfg.usd ?? exampleUsd(x.cfg.gpu)) * x.cfg.tp)],
    ["$ / 1M output tokens", (x) => (x.p.slo.point ? fmtUsd(P.costPerMillion(x.cfg.usd ?? exampleUsd(x.cfg.gpu), x.cfg.tp, x.p.slo.point.outputTokensPerS)) : "-")],
  ];
  const head = `<thead><tr><th scope="col">Metric</th>${cols.map((x) => `<th scope="col">${esc(`${x.cfg.tp}x ${x.cfg.gpu} ${x.cfg.quant}${x.cfg.kv === "fp8" ? ", kv fp8" : ""}`)}</th>`).join("")}</tr></thead>`;
  const body = rows.map(([label, f]) => `<tr><th scope="row">${esc(label)}</th>${cols.map((x) => `<td class="num">${x.err ? (label === "Fits" ? `<span class="bad-text">${esc(x.err)}</span>` : "-") : f(x)}</td>`).join("")}</tr>`).join("");
  $("cmp-table").innerHTML = head + `<tbody>${body}</tbody>`;
}

// ---------------------------------------------------------------------- fleet

const DEFAULT_CANDS = [
  { gpu: "H100-SXM", tp: 2, quant: "fp8", kv: "auto", usd: null },
  { gpu: "L40S", tp: 4, quant: "fp8", kv: "fp8", usd: null },
  { gpu: "L4", tp: 8, quant: "awq", kv: "auto", usd: null },
];

function drawCands() {
  $("fleet-cands").innerHTML = state.cands.map((c, i) => `
    <div class="cand" data-i="${i}">
      <div><label for="fg${i}">GPU</label><select id="fg${i}" data-f="gpu">${gpuOptions(c.gpu)}</select></div>
      <div><label for="ft${i}">TP</label><select id="ft${i}" data-f="tp">${tpOptions(c.tp)}</select></div>
      <div><label for="fq${i}">Weights</label><select id="fq${i}" data-f="quant">${quantOptions(c.quant)}</select></div>
      <div><label for="fk${i}">KV</label><select id="fk${i}" data-f="kv">${kvOptions(c.kv)}</select></div>
      <div><label for="fu${i}">$/GPU-hr</label><input id="fu${i}" data-f="usd" type="number" min="0" step="0.01" value="${c.usd ?? exampleUsd(c.gpu)}"></div>
      <button type="button" class="ghost" data-remove="${i}" aria-label="Remove candidate ${i + 1}">Remove</button>
    </div>`).join("");
  $("add-cand").disabled = state.cands.length >= 6;
}

function renderFleet() {
  const c = common();
  let spec;
  try {
    spec = currentSpec();
    const mlen = int("pmax", 0);
    const traffic = P.trafficProfile({
      requestsPerS: num("rps", 1),
      promptMean: c.promptTokens,
      outputMean: c.outputTokens,
      promptMax: mlen > 0 ? Math.max(1, mlen - c.outputTokens) : null,
      outputMax: mlen > 0 ? c.outputTokens : null,
      peakFactor: Math.max(1, num("peak", 1)),
    });
    const candidates = state.cands.map((x) => ({
      gpu: P.getGpu(x.gpu), tp: x.tp, quant: x.quant, kvDtype: x.kv, usdPerGpuHour: x.usd ?? exampleUsd(x.gpu),
    }));
    if (!candidates.length) throw new P.PlannerError("Add at least one candidate.");
    const res = P.planFleet(spec, candidates, traffic, { ttftMs: c.ttftMs, itlMs: c.itlMs },
      P.efficiency(c.mfu, c.mbu), P.vllmAssumptions(c.vllm), Math.max(1, int("minrep", 1)));
    $("fleet-rec").textContent = res.recommendation + " Prices are the values entered above (pre-filled with illustrative examples).";
    const head = "<thead><tr><th scope=\"col\">Config</th><th scope=\"col\">Users / replica</th><th scope=\"col\">Limited by</th><th scope=\"col\">Replicas</th><th scope=\"col\">GPUs</th><th scope=\"col\">Peak util</th><th scope=\"col\">$ / hour</th><th scope=\"col\">$ / month</th><th scope=\"col\">$ / 1M out</th></tr></thead>";
    const body = res.options.map((o, i) => {
      const label = esc(P.candidateLabel(o.candidate));
      if (!o.feasible) return `<tr><td>${label}</td><td colspan="8" class="bad-text" style="text-align:left;white-space:normal">${esc(o.reason)}</td></tr>`;
      return `<tr class="${i === 0 ? "best" : ""}"><td>${label}</td><td class="num">${fmtInt(o.slo.maxConcurrency)}</td><td>${esc(o.slo.limitedBy)}</td><td class="num">${fmtInt(o.replicas)}</td><td class="num">${fmtInt(o.gpus)}</td><td class="num">${nf(0).format(o.peakUtilization * 100)}%</td><td class="num">${fmtUsd(o.usdPerHour)}</td><td class="num">${fmtUsd(o.usdPerMonth)}</td><td class="num">${fmtUsd(o.usdPerMillionOutput)}</td></tr>`;
    }).join("");
    $("fleet-table").innerHTML = head + `<tbody>${body}</tbody>`;
  } catch (err) {
    $("fleet-rec").textContent = err.message;
    $("fleet-table").innerHTML = "";
  }
}

// ------------------------------------------------------------------ URL state

const encodeCfgs = (list) => list.map((c) => [c.gpu, c.tp, c.quant, c.kv, c.usd ?? ""].join(":")).join("|");
function decodeCfgs(text) {
  return text.split("|").filter(Boolean).slice(0, 6).map((s) => {
    const [gpu, tp, quant, kv, usd] = s.split(":");
    return {
      gpu: P.gpuCatalog()[gpu] ? gpu : "H100-SXM",
      tp: [1, 2, 4, 8].includes(+tp) ? +tp : 1,
      quant: QUANTS.includes(quant) ? quant : "bf16",
      kv: kv === "fp8" ? "fp8" : "auto",
      usd: usd === "" || usd === undefined || !Number.isFinite(+usd) ? null : +usd,
    };
  });
}

function writeUrl() {
  const q = new URLSearchParams();
  for (const el of document.querySelectorAll("#inputs [name], #panel-fleet [name]")) {
    if (el.value !== "") q.set(el.name, el.value);
  }
  q.set("tab", state.tab);
  q.set("cmp", encodeCfgs(state.cmp));
  q.set("fleet", encodeCfgs(state.cands));
  history.replaceState(null, "", `?${q.toString()}`);
}

function readUrl() {
  const q = new URLSearchParams(location.search);
  for (const el of document.querySelectorAll("#inputs [name], #panel-fleet [name]")) {
    if (!q.has(el.name)) continue;
    const v = q.get(el.name);
    if (el.tagName === "SELECT" && ![...el.options].some((o) => o.value === v)) continue;
    el.value = v;
  }
  if (q.has("usd")) $("price").dataset.example = "0";
  state.cmp = q.has("cmp") ? decodeCfgs(q.get("cmp")) : structuredClone(DEFAULT_CMP);
  state.cands = q.has("fleet") ? decodeCfgs(q.get("fleet")) : structuredClone(DEFAULT_CANDS);
  if (!state.cmp.length) state.cmp = structuredClone(DEFAULT_CMP);
  const tab = q.get("tab");
  return ["plan", "compare", "fleet"].includes(tab) ? tab : "plan";
}

// ---------------------------------------------------------------- interaction

let pending = 0;
function schedule() {
  cancelAnimationFrame(pending);
  pending = requestAnimationFrame(() => {
    if (state.tab === "plan") renderPlan();
    else if (state.tab === "compare") renderCompare();
    else renderFleet();
    writeUrl();
  });
}

function selectTab(tab, focus = false) {
  state.tab = tab;
  document.body.dataset.tab = tab;
  for (const btn of document.querySelectorAll('[role="tab"]')) {
    const on = btn.dataset.tab === tab;
    btn.setAttribute("aria-selected", String(on));
    btn.tabIndex = on ? 0 : -1;
    $(btn.getAttribute("aria-controls")).hidden = !on;
    if (on && focus) btn.focus();
  }
  schedule();
}

function syncExamplePrice() {
  const price = $("price");
  if (price.value === "" || price.dataset.example !== "0") {
    price.value = exampleUsd($("gpu").value);
    price.dataset.example = "1";
  }
}

function bindEditors(containerId, list, redraw) {
  const box = $(containerId);
  box.addEventListener("change", (e) => {
    const row = e.target.closest("[data-i]");
    if (!row || !e.target.dataset.f) return;
    const item = list()[+row.dataset.i];
    const f = e.target.dataset.f;
    if (f === "tp") item.tp = +e.target.value;
    else if (f === "usd") item.usd = e.target.value === "" ? null : +e.target.value;
    else item[f] = e.target.value;
    if (f === "gpu") {
      item.usd = null;
      redraw();
    }
    schedule();
  });
  box.addEventListener("click", (e) => {
    const idx = e.target.dataset.remove;
    if (idx === undefined) return;
    list().splice(+idx, 1);
    redraw();
    schedule();
  });
}

async function copyText(text, button) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.append(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }
  const old = button.textContent;
  button.textContent = "Copied";
  setTimeout(() => { button.textContent = old; }, 1400);
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const next = theme === "dark" ? "light" : "dark";
  $("theme-toggle").textContent = next === "light" ? "Light" : "Dark";
  $("theme-toggle").setAttribute("aria-label", `Switch to ${next} theme`);
}

async function init() {
  const [models, gpus] = await Promise.all([
    fetch("data/models.json").then((r) => r.json()),
    fetch("data/gpus.json").then((r) => r.json()),
  ]);
  P.loadCatalog(models, gpus);
  $("model").innerHTML = models.models.map((m) => `<option value="${esc(m.id)}">${esc(m.id)}</option>`).join("")
    + '<option value="custom">Custom (paste config.json)</option>';
  $("model").value = "llama-3.1-8b";
  $("gpu").innerHTML = gpuOptions("L40S");
  $("quant").value = "fp8";
  const tab = readUrl();
  syncExamplePrice();
  drawCmpEditors();
  drawCands();

  $("inputs").addEventListener("input", (e) => {
    if (e.target.id === "price") $("price").dataset.example = "0";
    if (e.target.id === "model") $("custom-wrap").open = e.target.value === "custom";
    if (e.target.id === "gpu") syncExamplePrice();
    schedule();
  });
  $("custom-config").addEventListener("input", () => {
    if ($("custom-config").value.trim()) $("model").value = "custom";
    schedule();
  });
  for (const id of ["platform", "namespace", "replicas"]) $(id).addEventListener("input", schedule);
  for (const id of ["rps", "peak", "pmax", "minrep"]) $(id).addEventListener("input", schedule);
  bindEditors("cmp-configs", () => state.cmp, drawCmpEditors);
  bindEditors("fleet-cands", () => state.cands, drawCands);
  $("add-cand").addEventListener("click", () => {
    state.cands.push({ gpu: "A100-80GB", tp: 2, quant: "bf16", kv: "auto", usd: null });
    drawCands();
    schedule();
  });

  const tabs = [...document.querySelectorAll('[role="tab"]')];
  tabs.forEach((btn, i) => {
    btn.addEventListener("click", () => selectTab(btn.dataset.tab));
    btn.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      const next = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
      selectTab(next.dataset.tab, true);
    });
  });

  $("copy-cmd").addEventListener("click", () => state.plan && copyText(state.plan.vllmCommand(), $("copy-cmd")));
  $("download-yaml").addEventListener("click", () => {
    if (!state.plan) return;
    const text = state.plan.k8sYaml(deployOpts());
    const url = URL.createObjectURL(new Blob([text], { type: "text/yaml" }));
    const a = Object.assign(document.createElement("a"), { href: url, download: `${P.resourceName(state.plan.servedName)}.k8s.yaml` });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  $("theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    applyTheme(next);
    try { localStorage.setItem("capplan-theme", next); } catch { /* storage unavailable */ }
  });
  applyTheme(document.documentElement.dataset.theme || "dark");
  $("custom-wrap").open = $("model").value === "custom";
  selectTab(tab);
}

init().catch((err) => {
  $("verdict").className = "verdict bad";
  $("verdict").textContent = `Failed to load planner data: ${err.message}`;
});
