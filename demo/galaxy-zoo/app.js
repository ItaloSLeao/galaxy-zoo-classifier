"use strict";

let study;
let staticMode = document.documentElement.dataset.demoMode === "static";
const names = ["soft", "hard", "smooth"];
const captions = {
  soft: "Soft (votos por imagem)",
  hard: "Hard (voto majoritário)",
  smooth: "Smooth (suavização uniforme)",
};
const colors = {soft: "#c4f2d3", hard: "#d6bd93", smooth: "#b6b9ec"};
const seeds = [42, 43, 44, 45, 46];
const $ = id => document.getElementById(id);
const number = new Intl.NumberFormat("pt-BR");
const fixed = new Intl.NumberFormat("pt-BR", {minimumFractionDigits: 4, maximumFractionDigits: 4});
const percentage = new Intl.NumberFormat("pt-BR", {style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1});
const predictsSpiral = logit => logit >= 0;
const className = value => value ? "Com braços espirais" : "Sem braços espirais";
const accessibleType = mode => ({f1: "F1-macro", pos: "Recall com braços", neg: "Recall sem braços"})[mode];

let imageRequest = null;
let currentImage = null;
let activeObjectUrl = null;
let imageVersion = 0;
let currentPrediction = null;
let attentionRegime = "soft";
let selectedExample = null;
let exampleRequest = null;
let examplePrediction = null;
let exampleAttentionRegime = "soft";

function status(id, message, error = false) {
  $(id).textContent = message;
  $(id).classList.toggle("error", error);
}

function renderScores(target, logits) {
  $(target).innerHTML = names.map((name, i) => {
    const score = logits ? 1 / (1 + Math.exp(-logits[i])) : null;
    return `
      <div class="score" style="--reg-color:${colors[name]}">
        <div class="score-top"><span class="score-name"><i aria-hidden="true"></i>${captions[name]}</span>
        <span class="score-value">${score === null ? "—" : percentage.format(score)}</span></div>
        <div class="score-bar" aria-hidden="true"><span style="width:${score === null ? 0 : score * 100}%"></span></div>
        <span class="score-label">${score === null ? "" : className(predictsSpiral(logits[i]))}</span>
      </div>`;
  }).join("");
}

function renderVerdict(logits) {
  const positiveCount = logits.filter(predictsSpiral).length;
  const hasSpiral = positiveCount > logits.length / 2;
  const agreement = hasSpiral ? positiveCount : logits.length - positiveCount;
  const verdict = $("model-verdict");
  $("verdict-label").textContent = hasSpiral ? "TEM ESPIRAL" : "NÃO TEM ESPIRAL";
  $("verdict-agreement").textContent = `${agreement} de ${logits.length} modelos`;
  verdict.dataset.spiral = String(hasSpiral);
  verdict.hidden = false;
}

function decodeBase64Bytes(encoded) {
  const raw = atob(encoded);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return bytes;
}

function drawAttentionOverlay(canvas, mapBytes, size) {
  if (!mapBytes || !size) {
    canvas.hidden = true;
    return;
  }
  const off = document.createElement("canvas");
  off.width = size;
  off.height = size;
  const octx = off.getContext("2d");
  const img = octx.createImageData(size, size);
  for (let i = 0; i < mapBytes.length; i++) {
    const v = mapBytes[i] / 255;
    let r, g, b;
    if (v < 0.55) {
      const t = v / 0.55;
      r = Math.round(184 + (196 - 184) * t);
      g = Math.round(110 + (242 - 110) * t);
      b = Math.round(255 + (211 - 255) * t);
    } else {
      const t = (v - 0.55) / 0.45;
      r = Math.round(196 + (255 - 196) * t);
      g = Math.round(242 + (209 - 242) * t);
      b = Math.round(211 + (102 - 211) * t);
    }
    const alpha = Math.round(Math.pow(v, 1.35) * 205);
    const p = i * 4;
    img.data[p] = r;
    img.data[p + 1] = g;
    img.data[p + 2] = b;
    img.data[p + 3] = alpha;
  }
  octx.putImageData(img, 0, 0);

  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, 256, 256);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(off, 0, 0, 256, 256);
  canvas.hidden = false;
}

function renderClassifierAttention() {
  const toggle = $("attention-toggle");
  const canvas = $("attention-canvas");
  const regimesBar = $("attention-regimes");
  const meta = $("attention-meta");
  const hasMaps = Boolean(currentPrediction?.maps?.length);
  toggle.disabled = !hasMaps;
  if (!hasMaps || !toggle.checked) {
    canvas.hidden = true;
    regimesBar.hidden = true;
    meta.hidden = true;
    return;
  }
  const index = names.indexOf(attentionRegime);
  drawAttentionOverlay(canvas, currentPrediction.maps[index], currentPrediction.mapSize);
  regimesBar.hidden = false;
  for (const button of regimesBar.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.value === attentionRegime));
  }
  const spiral = predictsSpiral(currentPrediction.logits[index]);
  $("attention-note").textContent =
    `CAM 64×64 (${attentionRegime}): áreas destacadas pesaram para ${spiral ? "presença de braços espirais" : "ausência de braços espirais"}.`;
  meta.hidden = false;
}

function renderExampleAttention() {
  const toggle = $("example-attention-toggle");
  const canvas = $("example-attention-canvas");
  const regimesBar = $("example-attention-regimes");
  const hasMaps = Boolean(examplePrediction?.maps?.length);
  toggle.disabled = !hasMaps;
  if (!hasMaps || !toggle.checked) {
    canvas.hidden = true;
    regimesBar.hidden = true;
    return;
  }
  const index = names.indexOf(exampleAttentionRegime);
  drawAttentionOverlay(canvas, examplePrediction.maps[index], examplePrediction.mapSize);
  regimesBar.hidden = false;
  for (const button of regimesBar.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.value === exampleAttentionRegime));
  }
}

async function requestPrediction(image, seed, signal) {
  if (staticMode) {
    if (!window.galaxyInference) throw new Error("Não foi possível carregar o classificador.");
    return window.galaxyInference.predictDetailed(image, seed, signal);
  }
  const response = await fetch("/api/predict?seed=" + encodeURIComponent(seed), {
    method: "POST", body: image, signal,
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Não foi possível classificar a imagem.");
  const maps = Array.isArray(result.maps) ? result.maps.map(decodeBase64Bytes) : null;
  return {logits: result.logits, maps, mapSize: result.mapSize || 64};
}

async function predictCurrent() {
  if (!currentImage) return;
  imageRequest?.abort();
  imageRequest = new AbortController();
  const {signal} = imageRequest;
  currentPrediction = null;
  renderClassifierAttention();
  renderScores("model-scores", null);
  $("model-verdict").hidden = true;
  status("status", "Calculando as três previsões…");
  const seed = $("infer-seed").value;

  try {
    const prediction = await requestPrediction(currentImage, seed, signal);
    if (signal.aborted) return;
    currentPrediction = prediction;
    renderScores("model-scores", prediction.logits);
    renderVerdict(prediction.logits);
    renderClassifierAttention();
    status("status", "Previsões atualizadas.");
  } catch (error) {
    if (!signal.aborted) status("status", error.message, true);
  }
}

async function showImage(file) {
  const source = URL.createObjectURL(file);
  imageRequest?.abort();
  const version = ++imageVersion;
  status("status", "Lendo a imagem…");
  const photo = new Image();
  photo.src = source;
  try {
    await photo.decode();
    if (version !== imageVersion) {
      URL.revokeObjectURL(source);
      return;
    }
    const width = photo.naturalWidth;
    const height = photo.naturalHeight;
    if (width * height > 25_000_000) {
      throw new Error("A imagem tem mais de 25 megapixels.");
    }
    currentImage = file;
    if (activeObjectUrl) URL.revokeObjectURL(activeObjectUrl);
    activeObjectUrl = source;

    $("photo").src = source;
    $("photo").alt = "Galáxia enviada para classificação";
    $("photo-box").hidden = false;
    $("photo-placeholder").hidden = true;
    $("photo-label").textContent = "Imagem enviada";
    $("replace-photo-label").textContent = "Trocar imagem";
    $("photo-id").textContent = file.name;
    $("photo-id").title = file.name;
    $("dimensions").textContent = width + " × " + height + " px";
    $("drop-zone").scrollIntoView({block: "start"});
    predictCurrent();
  } catch (error) {
    URL.revokeObjectURL(source);
    if (version === imageVersion) {
      status("status", error.message === "A imagem tem mais de 25 megapixels." ? error.message :
        "Não foi possível ler a imagem. Use um JPG, PNG ou WebP válido.", true);
    }
  }
}

function upload(file) {
  if (!file) return;
  if (file.size > 12_000_000 || !["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
    status("status", "Escolha um JPG, PNG ou WebP com até 12 MB.", true);
    return;
  }
  showImage(file);
}

function setupClassifier() {
  for (const button of document.querySelectorAll("[data-upload]")) {
    button.addEventListener("click", () => $("file-input").click());
  }
  const field = $("file-input");
  field.addEventListener("change", () => {
    upload(field.files[0]);
    field.value = "";
  });
  const drop = $("drop-zone");
  drop.addEventListener("dragover", event => {
    event.preventDefault();
    drop.classList.add("dragging");
  });
  drop.addEventListener("dragleave", event => {
    if (!drop.contains(event.relatedTarget)) drop.classList.remove("dragging");
  });
  drop.addEventListener("drop", event => {
    event.preventDefault();
    drop.classList.remove("dragging");
    upload(event.dataTransfer.files[0]);
  });
  $("infer-seed").addEventListener("change", predictCurrent);
  $("attention-toggle").addEventListener("change", renderClassifierAttention);
  for (const button of $("attention-regimes").querySelectorAll("button")) {
    button.addEventListener("click", () => {
      attentionRegime = button.value;
      renderClassifierAttention();
    });
  }
  renderScores("model-scores", null);
}

async function predictExample() {
  if (!selectedExample) return;
  exampleRequest?.abort();
  exampleRequest = new AbortController();
  const {signal} = exampleRequest;
  const seed = $("example-seed").value;
  examplePrediction = null;
  renderExampleAttention();
  renderScores("example-scores", null);
  status("example-status", "Calculando as três previsões…");
  try {
    const sample = await fetch(selectedExample.image, {signal});
    if (!sample.ok) throw new Error("Não foi possível carregar a imagem de exemplo.");
    const image = await sample.blob();
    const prediction = await requestPrediction(image, seed, signal);
    if (signal.aborted) return;
    examplePrediction = prediction;
    renderScores("example-scores", prediction.logits);
    renderExampleAttention();
    status("example-status", "Previsões atualizadas.");
  } catch (error) {
    if (!signal.aborted) status("example-status", error.message, true);
  }
}

async function loadQuickSample(sample) {
  status("status", "Carregando galáxia do estudo…");
  try {
    const response = await fetch(sample.image);
    if (!response.ok) throw new Error("Não foi possível carregar a galáxia de exemplo.");
    const blob = await response.blob();
    const file = new File([blob], sample.id, {type: blob.type || "image/jpeg"});
    await showImage(file);
    $("photo-label").textContent = sample.label;
  } catch (error) {
    status("status", error.message, true);
  }
}

function setupQuickSamples() {
  const container = $("quick-samples");
  const list = $("quick-samples-list");
  if (!study?.samples?.length) {
    container.hidden = true;
    return;
  }
  const chips = study.samples.map(sample => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "quick-chip";
    const img = document.createElement("img");
    img.src = sample.image;
    img.alt = "";
    const text = document.createElement("span");
    text.textContent = sample.label;
    button.append(img, text);
    button.addEventListener("click", () => loadQuickSample(sample));
    return button;
  });
  list.replaceChildren(...chips);
  container.hidden = false;
}

function setupExamples() {
  for (const sample of study.samples) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "sample";
    button.setAttribute("aria-pressed", "false");
    button.setAttribute("aria-controls", "example-detail");
    const frame = document.createElement("span");
    frame.className = "sample-photo";
    const photo = document.createElement("img");
    photo.src = sample.image;
    photo.alt = "";
    frame.appendChild(photo);
    const label = document.createElement("span");
    label.textContent = sample.label;
    button.append(frame, label);
    button.addEventListener("click", () => {
      selectedExample = sample;
      for (const option of $("examples").querySelectorAll("button")) {
        option.setAttribute("aria-pressed", String(option === button));
      }
      const yes = Math.round(sample.votes * sample.fraction);
      $("example-photo").src = sample.image;
      $("example-photo").alt = `Galáxia ${sample.id.replace(/\.jpg$/i, "")}, do teste Galaxy Zoo 2`;
      $("example-label").textContent = sample.label;
      $("example-votes").textContent = `${yes} de ${sample.votes} votos indicaram braços espirais (${percentage.format(sample.fraction)}).`;
      $("example-detail").hidden = false;
      predictExample();
    });
    $("examples").appendChild(button);
  }
  $("example-seed").addEventListener("change", predictExample);
  $("example-attention-toggle").addEventListener("change", renderExampleAttention);
  for (const button of $("example-attention-regimes").querySelectorAll("button")) {
    button.addEventListener("click", () => {
      exampleAttentionRegime = button.value;
      renderExampleAttention();
    });
  }
  $("examples").closest("section").hidden = study.samples.length === 0;
}

function setupSelects() {
  for (const id of ["infer-seed", "matrix-seed", "example-seed"]) {
    $(id).replaceChildren(...seeds.map(seed => new Option(String(seed), String(seed))));
  }
}

let currentRegime = "soft";
let hoverIndex = null;
let lossHoverIndex = null;
let calRef = "fracao";
let calHoverBin = null;
let strataKind = "margem";
let threshHoverIndex = null;

function drawConfusion() {
  const seed = $("matrix-seed").value;
  const result = study.results[seed][currentRegime];
  const [[tn, fp], [fn, tp]] = result.matrix;
  $("confusion-table").innerHTML = `
  <table class="matrix">
    <thead><tr><th scope="col"></th><th scope="col">Sem braços</th><th scope="col">Com braços</th></tr></thead>
    <tbody>
      <tr><th scope="row">Sem braços</th><td>${number.format(tn)}<span class="matrix-note">Verdadeiro negativo</span></td><td class="off">${number.format(fp)}<span class="matrix-note">Falso positivo</span></td></tr>
      <tr><th scope="row">Com braços</th><td class="off">${number.format(fn)}<span class="matrix-note">Falso negativo</span></td><td>${number.format(tp)}<span class="matrix-note">Verdadeiro positivo</span></td></tr>
    </tbody>
  </table>`;
  $("matrix-summary").textContent = `F1-macro de ${fixed.format(result.f1)} em ${number.format(study.count)} imagens.`;
  for (const button of $("matrix-regimes").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.value === currentRegime));
  }
}

function chartTable(metric) {
  const format = metric === "f1" ? fixed : percentage;
  const header = `<thead><tr><th scope="col">Semente</th>${names.map(name => `<th scope="col">${name}</th>`).join("")}</tr></thead>`;
  const body = seeds.map(seed => `<tr><th scope="row">${seed}</th>${names.map(name =>
    `<td>${format.format(study.results[seed][name][metric])}</td>`
  ).join("")}</tr>`).join("");
  $("metric-table").innerHTML = header + "<tbody>" + body + "</tbody>";
}

function drawChart() {
  const metric = $("chart-metric").value;
  if (!study || $("resultados").hidden) return;
  const canvas = $("chart");
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const ratio = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const points = names.map(name => seeds.map(seed => study.results[seed][name][metric]));
  const values = points.flat();
  const tick = metric === "f1" ? .02 : .10;
  const min = Math.floor(Math.min(...values) / tick) * tick;
  const max = Math.ceil(Math.max(...values) / tick) * tick;
  const left = 47, right = width - 16, top = 21, bottom = height - 33;
  const xAt = i => left + i * (right - left) / (seeds.length - 1);
  const yAt = value => bottom - ((value - min) / (max - min || 1)) * (bottom - top);
  ctx.font = '12px "Falling Sky", system-ui, sans-serif';
  ctx.textBaseline = "middle";
  ctx.textAlign = "right";
  ctx.lineWidth = 1;
  for (let value = min; value <= max + 1e-9; value += tick) {
    const y = yAt(value);
    ctx.strokeStyle = "#2c383a";
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(right, y);
    ctx.stroke();
    ctx.fillStyle = "#abb6b1";
    const label = metric === "f1" ? value.toFixed(2).replace(".", ",") : Math.round(value * 100) + "%";
    ctx.fillText(label, left - 8, y);
  }
  ctx.textAlign = "center";
  ctx.fillStyle = "#abb6b1";
  seeds.forEach((seed, i) => ctx.fillText(seed, xAt(i), bottom + 20));
  if (hoverIndex !== null) {
    ctx.strokeStyle = "#60716b";
    ctx.beginPath();
    ctx.moveTo(xAt(hoverIndex), top);
    ctx.lineTo(xAt(hoverIndex), bottom);
    ctx.stroke();
  }
  names.forEach((name, n) => {
    ctx.strokeStyle = colors[name];
    ctx.lineWidth = 2;
    ctx.setLineDash(n === 1 ? [5, 4] : n === 2 ? [2, 4] : []);
    ctx.beginPath();
    points[n].forEach((value, i) => i ? ctx.lineTo(xAt(i), yAt(value)) : ctx.moveTo(xAt(i), yAt(value)));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = colors[name];
    points[n].forEach((value, i) => {
      ctx.beginPath();
      ctx.arc(xAt(i), yAt(value), hoverIndex === i ? 4.7 : 3.4, 0, Math.PI * 2);
      ctx.fill();
    });
  });
}

function drawThresholdChart() {
  const th = study?.analysis?.thresholds;
  if (!th || $("resultados").hidden) return;
  const canvas = $("thresh-chart");
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const ratio = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);

  const vals = th.values;
  const all = names.flatMap(name => th.f1[name]);
  const min = Math.floor(Math.min(...all) / 0.1) * 0.1;
  const max = Math.ceil(Math.max(...all) / 0.1) * 0.1;
  const left = 47, right = width - 16, top = 18, bottom = height - 30;
  const xAt = i => left + i * (right - left) / (vals.length - 1);
  const yAt = value => bottom - ((value - min) / (max - min || 1)) * (bottom - top);

  ctx.font = '12px "Falling Sky", system-ui, sans-serif';
  ctx.textBaseline = "middle";
  ctx.textAlign = "right";
  ctx.lineWidth = 1;
  for (let value = min; value <= max + 1e-9; value += 0.1) {
    const y = yAt(value);
    ctx.strokeStyle = "#263235";
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(right, y);
    ctx.stroke();
    ctx.fillStyle = "#abb6b1";
    ctx.fillText(value.toFixed(2).replace(".", ","), left - 8, y);
  }
  ctx.textAlign = "center";
  ctx.fillStyle = "#abb6b1";
  vals.forEach((v, i) => {
    if (Math.round(v * 100) % 10 === 0) ctx.fillText(v.toFixed(2).replace(".", ","), xAt(i), bottom + 18);
  });

  const officialIdx = vals.findIndex(v => Math.abs(v - 0.5) < 1e-6);
  if (officialIdx >= 0) {
    ctx.strokeStyle = "#cc8bff88";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(xAt(officialIdx), top);
    ctx.lineTo(xAt(officialIdx), bottom);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  if (threshHoverIndex !== null) {
    ctx.strokeStyle = "#60716b";
    ctx.beginPath();
    ctx.moveTo(xAt(threshHoverIndex), top);
    ctx.lineTo(xAt(threshHoverIndex), bottom);
    ctx.stroke();
  }
  names.forEach((name, n) => {
    ctx.strokeStyle = colors[name];
    ctx.lineWidth = 2;
    ctx.setLineDash(n === 1 ? [5, 4] : n === 2 ? [2, 4] : []);
    ctx.beginPath();
    th.f1[name].forEach((value, i) => i ? ctx.lineTo(xAt(i), yAt(value)) : ctx.moveTo(xAt(i), yAt(value)));
    ctx.stroke();
    ctx.setLineDash([]);
    if (threshHoverIndex !== null) {
      ctx.fillStyle = colors[name];
      ctx.beginPath();
      ctx.arc(xAt(threshHoverIndex), yAt(th.f1[name][threshHoverIndex]), 4.2, 0, Math.PI * 2);
      ctx.fill();
    }
  });
}

function drawCalibrationChart() {
  const cal = study?.analysis?.calibration;
  if (!cal || $("resultados").hidden) return;
  const canvas = $("cal-chart");
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const ratio = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);

  const left = 44, right = width - 16, top = 16, bottom = height - 30;
  const xAt = v => left + v * (right - left);
  const yAt = v => bottom - v * (bottom - top);

  ctx.font = '12px "Falling Sky", system-ui, sans-serif';
  ctx.textBaseline = "middle";
  ctx.lineWidth = 1;
  for (let t = 0; t <= 1.001; t += 0.25) {
    const y = yAt(t);
    ctx.strokeStyle = "#263235";
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(right, y);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillStyle = "#abb6b1";
    ctx.fillText(Math.round(t * 100) + "%", left - 8, y);
    ctx.textAlign = "center";
    ctx.fillText(Math.round(t * 100) + "%", xAt(t), bottom + 18);
  }

  ctx.strokeStyle = "#5c6f69";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(xAt(0), yAt(0));
  ctx.lineTo(xAt(1), yAt(1));
  ctx.stroke();
  ctx.setLineDash([]);

  names.forEach((name, n) => {
    const pts = cal.bins[name];
    ctx.strokeStyle = colors[name];
    ctx.lineWidth = 2;
    ctx.setLineDash(n === 1 ? [5, 4] : n === 2 ? [2, 4] : []);
    ctx.beginPath();
    pts.forEach((pt, i) => {
      const px = xAt(pt.score);
      const py = yAt(pt[calRef]);
      if (i) ctx.lineTo(px, py);
      else ctx.moveTo(px, py);
    });
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = colors[name];
    pts.forEach(pt => {
      ctx.beginPath();
      ctx.arc(xAt(pt.score), yAt(pt[calRef]), calHoverBin === pt.bin ? 4.8 : 3.2, 0, Math.PI * 2);
      ctx.fill();
    });
  });
}

function renderEceStrip() {
  const ece = study?.analysis?.calibration?.ece?.[calRef];
  if (!ece) return;
  const bestVal = Math.min(...names.map(name => ece[name]));
  $("ece-strip").innerHTML = names.map(name => `
    <div class="ece-chip${ece[name] === bestVal ? " best" : ""}" style="--reg-color:${colors[name]}">
      <span>ECE ${name} (${calRef === "fracao" ? "votos" : "maioria"})</span>
      <strong>${fixed.format(ece[name])}</strong>
    </div>`).join("");
}

function renderStrata() {
  const entries = study?.analysis?.strata?.[strataKind];
  if (!entries) return;
  const signedOne = new Intl.NumberFormat("pt-BR", {minimumFractionDigits: 1, maximumFractionDigits: 1, signDisplay: "always"});
  $("strata-list").innerHTML = entries.map(entry => {
    const netClass = entry.netSoftSmooth < 0 ? " neg" : "";
    return `
      <div class="stratum-card">
        <div class="stratum-head">
          <strong>${entry.label}</strong>
          <span>${number.format(entry.n)} galáxias</span>
          <span class="stratum-net${netClass}">soft − smooth: ${signedOne.format(entry.netSoftSmooth)} / semente</span>
        </div>
        ${names.map(name => `
          <div class="gen-row" style="--reg-color:${colors[name]}">
            <span>${name}</span>
            <div class="gen-track"><span style="width:${(entry.f1[name] * 100).toFixed(1)}%"></span></div>
            <em>${fixed.format(entry.f1[name])}</em>
          </div>`).join("")}
      </div>`;
  }).join("");
  for (const button of $("strata-switch").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.value === strataKind));
  }
}

function setupAnalysisPanels() {
  const analysis = study?.analysis;
  const section = $("analysis-section");
  if (!analysis || !section) return;

  if (analysis.summary) {
    const rows = [
      {label: "F1-macro", key: "f1", format: fixed, higher: true},
      {label: "Acurácia", key: "accuracy", format: percentage, higher: true},
      {label: "ROC-AUC", key: "rocAuc", format: fixed, higher: true},
      {label: "Average Precision (AP)", key: "ap", format: fixed, higher: true},
      {label: "Recall (com braços)", key: "recallPos", format: percentage, higher: true},
      {label: "Recall (sem braços)", key: "recallNeg", format: percentage, higher: true},
      {label: "Brier (maioria)", key: "brier", format: fixed, higher: false},
      {label: "MSE (fração de votos)", key: "mseVotes", format: fixed, higher: false},
    ];
    const head = `<thead><tr><th scope="col">Métrica</th>${names.map(n => `<th scope="col">${n}</th>`).join("")}</tr></thead>`;
    const body = rows.map(row => {
      const vals = names.map(n => analysis.summary[n][row.key]);
      const target = row.higher ? Math.max(...vals) : Math.min(...vals);
      return `<tr><th scope="row">${row.label}</th>${names.map((n, i) =>
        `<td${vals[i] === target ? ' class="best"' : ""}>${row.format.format(vals[i])}</td>`
      ).join("")}</tr>`;
    }).join("");
    $("summary-table").innerHTML = head + "<tbody>" + body + "</tbody>";
  }

  if (analysis.contrasts) {
    const pts = new Intl.NumberFormat("pt-BR", {minimumFractionDigits: 2, maximumFractionDigits: 2, signDisplay: "always"});
    const maxEdge = Math.max(...analysis.contrasts.map(c => Math.abs(c.ciHigh)), 0.015);
    const span = maxEdge * 1.15;
    const toPct = v => ((v + 0.002) / (span + 0.002)) * 100;
    const zeroPct = toPct(0);
    $("contrasts-list").innerHTML = analysis.contrasts.map(item => {
      const lo = Math.max(0, toPct(item.ciLow));
      const hi = Math.min(100, toPct(item.ciHigh));
      const mid = Math.max(0, Math.min(100, toPct(item.delta)));
      return `
        <div class="contrast-item">
          <div class="contrast-head">
            <strong>${item.label}</strong>
            <span class="contrast-delta">${pts.format(item.delta * 100)} p.p.</span>
          </div>
          <div class="contrast-bar" aria-hidden="true">
            <span class="contrast-zero" style="left:${zeroPct.toFixed(1)}%"></span>
            <span class="contrast-ci" style="left:${lo.toFixed(1)}%;width:${Math.max(1.5, hi - lo).toFixed(1)}%"></span>
            <span class="contrast-point" style="left:${mid.toFixed(1)}%"></span>
          </div>
          <div class="contrast-meta">
            <span>IC 95%: ${pts.format(item.ciLow * 100)} a ${pts.format(item.ciHigh * 100)} p.p.</span>
            <span>${item.seedsWon} de ${item.nSeeds} sementes</span>
          </div>
        </div>`;
    }).join("");
  }

  if (analysis.calibration) {
    $("cal-legend").innerHTML = names.map(name => `<span class="legend-key" style="--reg-color:${colors[name]}">${name}</span>`).join("");
    for (const button of $("cal-ref-switch").querySelectorAll("button")) {
      button.addEventListener("click", () => {
        calRef = button.value;
        for (const opt of $("cal-ref-switch").querySelectorAll("button")) {
          opt.setAttribute("aria-pressed", String(opt.value === calRef));
        }
        $("cal-value").textContent = "";
        renderEceStrip();
        drawCalibrationChart();
      });
    }
    $("cal-chart").addEventListener("pointermove", event => {
      const width = $("cal-chart").clientWidth;
      const x = event.clientX - $("cal-chart").getBoundingClientRect().left;
      const score = Math.max(0, Math.min(0.999, (x - 44) / (width - 60)));
      const bin = Math.min(9, Math.floor(score * 10));
      if (calHoverBin === bin) return;
      calHoverBin = bin;
      const parts = names.map(name => {
        const pt = analysis.calibration.bins[name].find(p => p.bin === bin);
        return pt ? `${name} ${percentage.format(pt[calRef])}` : null;
      }).filter(Boolean);
      $("cal-value").textContent = parts.length ? `Faixa ${bin * 10}–${(bin + 1) * 10}%: ${parts.join(", ")}` : "";
      drawCalibrationChart();
    });
    $("cal-chart").addEventListener("pointerleave", () => {
      calHoverBin = null;
      $("cal-value").textContent = "";
      drawCalibrationChart();
    });
    new ResizeObserver(drawCalibrationChart).observe($("cal-chart-wrap"));
    renderEceStrip();
  }

  if (analysis.strata) {
    for (const button of $("strata-switch").querySelectorAll("button")) {
      button.addEventListener("click", () => {
        strataKind = button.value;
        renderStrata();
      });
    }
    renderStrata();
  }

  if (analysis.thresholds) {
    $("thresh-legend").innerHTML = names.map(name => `<span class="legend-key" style="--reg-color:${colors[name]}">${name}</span>`).join("");
    $("thresh-chart").addEventListener("pointermove", event => {
      const width = $("thresh-chart").clientWidth;
      const x = event.clientX - $("thresh-chart").getBoundingClientRect().left;
      const last = analysis.thresholds.values.length - 1;
      const idx = Math.max(0, Math.min(last, Math.round((x - 47) * last / (width - 63))));
      if (threshHoverIndex === idx) return;
      threshHoverIndex = idx;
      const tVal = analysis.thresholds.values[idx].toFixed(2).replace(".", ",");
      const parts = names.map(name => `${name} ${fixed.format(analysis.thresholds.f1[name][idx])}`);
      $("thresh-value").textContent = `Limiar ${tVal}: ${parts.join(", ")}`;
      drawThresholdChart();
    });
    $("thresh-chart").addEventListener("pointerleave", () => {
      threshHoverIndex = null;
      $("thresh-value").textContent = "";
      drawThresholdChart();
    });
    new ResizeObserver(drawThresholdChart).observe($("thresh-chart-wrap"));
  }

  section.hidden = false;
}

function setupDashboard() {
  const points = new Intl.NumberFormat("pt-BR", {
    minimumFractionDigits: 2, maximumFractionDigits: 2, signDisplay: "always",
  });
  const delta = study.means.soft - study.means.smooth;
  $("study-summary").textContent = `${number.format(study.count)} galáxias foram avaliadas nos três regimes, com cinco sementes por regime.`;
  const unit = document.createElement("span");
  unit.textContent = " p.p.";
  $("effect-number").append(points.format(delta * 100), unit);
  $("effect-number").closest(".effect").hidden = false;
  if (study.ci) {
    $("effect-ci").textContent = `IC de 95%: ${points.format(study.ci[0] * 100)} a ${points.format(study.ci[1] * 100)} p.p.`;
    $("effect-ci").hidden = false;
  }
  $("metric-cards").innerHTML = names.map(name => `
    <div class="metric" style="--reg-color:${colors[name]}">
      <span>${captions[name]}</span>
      <strong>${fixed.format(study.means[name])}</strong><em>F1-macro médio</em>
    </div>`).join("");
  $("legend").innerHTML = names.map(name => `<span class="legend-key" style="--reg-color:${colors[name]}">${name}</span>`).join("");
  for (const name of names) {
    const button = document.createElement("button");
    button.type = "button";
    button.value = name;
    button.textContent = name;
    button.addEventListener("click", () => {
      currentRegime = name;
      drawConfusion();
    });
    $("matrix-regimes").appendChild(button);
  }
  $("matrix-seed").addEventListener("change", drawConfusion);
  $("chart-metric").addEventListener("change", () => {
    const metric = $("chart-metric").value;
    $("chart").setAttribute("aria-label", accessibleType(metric) + " por semente");
    chartTable(metric);
    $("chart-value").textContent = "";
    hoverIndex = null;
    drawChart();
  });
  $("chart").addEventListener("pointermove", event => {
    const width = $("chart").clientWidth;
    const x = event.clientX - $("chart").getBoundingClientRect().left;
    const index = Math.max(0, Math.min(4, Math.round((x - 47) * 4 / (width - 63))));
    if (hoverIndex === index) return;
    hoverIndex = index;
    const seed = seeds[index];
    const metric = $("chart-metric").value;
    const format = metric === "f1" ? fixed : percentage;
    const scores = names.map(name => `${name} ${format.format(study.results[seed][name][metric])}`);
    $("chart-value").textContent = `Semente ${seed}: ${scores.join(", ")}`;
    drawChart();
  });
  $("chart").addEventListener("pointerleave", () => {
    hoverIndex = null;
    $("chart-value").textContent = "";
    drawChart();
  });
  new ResizeObserver(drawChart).observe($("chart-wrap"));
  chartTable("f1");
  drawConfusion();
}

function setupHero() {
  const hero = $("cover");
  const space = $("space-viewport");
  const toggle = $("motion-toggle");
  const tip = toggle?.querySelector(".brand-ii-tip");
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  let paused = false;

  function updateMotion() {
    const animate = !paused && !reducedMotion.matches;
    hero.classList.toggle("is-animated", animate);
    space?.classList.toggle("is-animated", animate);
    if (!toggle) return;
    toggle.disabled = reducedMotion.matches;
    toggle.setAttribute("aria-pressed", String(!animate));
    toggle.setAttribute("aria-label", animate ? "Pausar animações" : "Retomar animações");
    if (tip) tip.textContent = animate ? "⏸ pausar animações" : "▶ retomar animações";
  }

  toggle?.addEventListener("click", () => {
    if (reducedMotion.matches) return;
    paused = !paused;
    updateMotion();
  });
  reducedMotion.addEventListener("change", updateMotion);
  updateMotion();
}

function setupAudio() {
  const THEME_URL = "assets/star-wars-theme.mp3";
  const SCREAM_URL = "assets/r2d2-scream.mp3";
  const THEME_LOOP_START = 0.55;
  const THEME_VOLUME = 0.42;
  const THEME_DUCK_VOLUME = 0.24;
  const SCREAM_VOLUME = 0.56;
  const FIRST_SCREAM_DELAY = [12_000, 22_000];
  const NEXT_SCREAM_DELAY = [20_000, 45_000];
  const UNLOCK_EVENTS = ["pointerdown", "touchend", "click", "keydown"];

  const toggle = $("sound-toggle");
  const tip = toggle?.querySelector(".sound-tip");
  const AudioCtx = window.AudioContext || window.webkitAudioContext;

  let useFallback = !AudioCtx || location.protocol === "file:";
  let soundEnabled = true;
  let firstScream = true;
  let screamTimer = null;
  let unlockAttached = false;

  let ctx = null;
  let masterGain = null;
  let themeGain = null;
  let themeBufferPromise = null;
  let screamBufferPromise = null;
  let themeSource = null;
  let themeStarting = false;
  let screamSource = null;

  let fallbackTheme = null;
  let fallbackScream = null;

  function randomDelay([minMs, maxMs]) {
    return Math.round(minMs + Math.random() * (maxMs - minMs));
  }

  function isPlaying() {
    if (!soundEnabled) return false;
    if (useFallback) return Boolean(fallbackTheme && !fallbackTheme.paused);
    return Boolean(ctx && ctx.state === "running");
  }

  function updateButton() {
    if (!toggle) return;
    const playing = isPlaying();
    toggle.setAttribute("aria-pressed", String(playing));
    if (soundEnabled && !playing) toggle.setAttribute("data-pending", "true");
    else toggle.removeAttribute("data-pending");
    if (!playing) toggle.removeAttribute("data-r2d2");
    if (tip) tip.textContent = playing ? "🔇 silenciar som" : "🔊 ativar som";
  }

  function clearScreamTimer() {
    if (screamTimer !== null) {
      clearTimeout(screamTimer);
      screamTimer = null;
    }
  }

  function stopActiveScream() {
    if (useFallback) {
      if (fallbackScream && !fallbackScream.paused) {
        fallbackScream.pause();
        fallbackScream.currentTime = 0;
      }
      if (fallbackTheme) fallbackTheme.volume = THEME_VOLUME;
      toggle?.removeAttribute("data-r2d2");
      return;
    }
    if (screamSource) {
      const active = screamSource;
      screamSource = null;
      try { active.stop(); } catch {}
      try { active.disconnect(); } catch {}
    }
    toggle?.removeAttribute("data-r2d2");
    if (ctx && themeGain) {
      const now = ctx.currentTime;
      themeGain.gain.cancelScheduledValues(now);
      themeGain.gain.setValueAtTime(THEME_VOLUME, now);
    }
  }

  function scheduleNextScream() {
    clearScreamTimer();
    if (!isPlaying()) return;
    if (!useFallback && screamSource) return;
    if (useFallback && fallbackScream && !fallbackScream.paused) return;
    const range = firstScream ? FIRST_SCREAM_DELAY : NEXT_SCREAM_DELAY;
    screamTimer = setTimeout(() => {
      screamTimer = null;
      triggerScream();
    }, randomDelay(range));
  }

  function ensureContext() {
    if (useFallback) return null;
    if (!ctx) {
      try {
        ctx = new AudioCtx();
        masterGain = ctx.createGain();
        masterGain.gain.value = 1;
        masterGain.connect(ctx.destination);
        themeGain = ctx.createGain();
        themeGain.gain.value = THEME_VOLUME;
        themeGain.connect(masterGain);
        ctx.addEventListener("statechange", () => {
          if (ctx.state === "running" && soundEnabled) {
            detachUnlockListeners();
            ensureThemePlaying();
            if (themeSource && screamTimer === null && !screamSource) {
              scheduleNextScream();
            }
          }
          updateButton();
        });
      } catch {
        useFallback = true;
        ctx = null;
        return null;
      }
    }
    return ctx;
  }

  function decodeAsset(url) {
    const context = ensureContext();
    if (!context) return Promise.reject(new Error("Web Audio indisponível."));
    return fetch(url)
      .then(response => {
        if (!response.ok) throw new Error();
        return response.arrayBuffer();
      })
      .then(bytes => context.decodeAudioData(bytes));
  }

  function loadThemeBuffer() {
    if (!themeBufferPromise) {
      themeBufferPromise = decodeAsset(THEME_URL).catch(error => {
        themeBufferPromise = null;
        throw error;
      });
    }
    return themeBufferPromise;
  }

  function loadScreamBuffer() {
    if (!screamBufferPromise) {
      screamBufferPromise = decodeAsset(SCREAM_URL).catch(error => {
        screamBufferPromise = null;
        throw error;
      });
    }
    return screamBufferPromise;
  }

  function ensureFallbackElements() {
    if (!fallbackTheme) {
      fallbackTheme = new Audio(THEME_URL);
      fallbackTheme.preload = "auto";
      fallbackTheme.volume = THEME_VOLUME;
      fallbackTheme.addEventListener("ended", () => {
        if (!soundEnabled) return;
        fallbackTheme.currentTime = fallbackTheme.duration > THEME_LOOP_START + 1 ? THEME_LOOP_START : 0;
        fallbackTheme.play().catch(() => {});
      });
      fallbackTheme.addEventListener("play", () => {
        detachUnlockListeners();
        if (screamTimer === null && (!fallbackScream || fallbackScream.paused)) {
          scheduleNextScream();
        }
        updateButton();
      });
      fallbackTheme.addEventListener("pause", updateButton);
    }
    if (!fallbackScream) {
      fallbackScream = new Audio(SCREAM_URL);
      fallbackScream.preload = "auto";
      fallbackScream.volume = SCREAM_VOLUME;
      fallbackScream.addEventListener("ended", () => {
        if (fallbackTheme) fallbackTheme.volume = THEME_VOLUME;
        toggle?.removeAttribute("data-r2d2");
        if (soundEnabled && isPlaying()) scheduleNextScream();
      });
    }
  }

  function startFallbackPlayback() {
    ensureFallbackElements();
    if (!soundEnabled) return;
    if (fallbackTheme.currentTime === 0 && fallbackTheme.readyState >= 1 && fallbackTheme.duration > THEME_LOOP_START + 1) {
      fallbackTheme.currentTime = THEME_LOOP_START;
    }
    fallbackTheme.play().then(() => {
      updateButton();
    }).catch(() => {
      updateButton();
    });
  }

  async function ensureThemePlaying() {
    if (!soundEnabled) return;
    if (useFallback) {
      startFallbackPlayback();
      return;
    }
    const context = ensureContext();
    if (!context || context.state !== "running" || themeSource || themeStarting) return;
    themeStarting = true;
    try {
      const buffer = await loadThemeBuffer();
      if (!soundEnabled || !ctx || ctx.state !== "running" || themeSource) return;
      const source = ctx.createBufferSource();
      const loopStart = buffer.duration > THEME_LOOP_START + 1 ? THEME_LOOP_START : 0;
      source.buffer = buffer;
      source.loop = true;
      source.loopStart = loopStart;
      source.loopEnd = buffer.duration;
      source.connect(themeGain);
      source.addEventListener("ended", () => {
        if (themeSource === source) themeSource = null;
      });
      source.start(0, loopStart);
      themeSource = source;
      scheduleNextScream();
    } catch {
      useFallback = true;
      startFallbackPlayback();
    } finally {
      themeStarting = false;
      updateButton();
    }
  }

  async function triggerScream() {
    if (!isPlaying()) return;
    if (document.hidden) {
      scheduleNextScream();
      return;
    }
    firstScream = false;

    if (useFallback) {
      ensureFallbackElements();
      if (!fallbackScream.paused) return;
      if (fallbackTheme) fallbackTheme.volume = THEME_DUCK_VOLUME;
      fallbackScream.currentTime = 0;
      toggle?.setAttribute("data-r2d2", "true");
      fallbackScream.play().catch(() => {
        if (fallbackTheme) fallbackTheme.volume = THEME_VOLUME;
        toggle?.removeAttribute("data-r2d2");
        scheduleNextScream();
      });
      return;
    }

    if (screamSource) return;
    try {
      const buffer = await loadScreamBuffer();
      if (!isPlaying() || screamSource) return;
      const now = ctx.currentTime;
      const dur = buffer.duration;

      const env = ctx.createGain();
      env.gain.setValueAtTime(0.0001, now);
      env.gain.linearRampToValueAtTime(SCREAM_VOLUME, now + 0.05);
      if (dur > 0.16) {
        env.gain.setValueAtTime(SCREAM_VOLUME, now + dur - 0.08);
        env.gain.linearRampToValueAtTime(0.0001, now + dur);
      }
      env.connect(masterGain);

      themeGain.gain.cancelScheduledValues(now);
      themeGain.gain.setValueAtTime(themeGain.gain.value, now);
      themeGain.gain.linearRampToValueAtTime(THEME_DUCK_VOLUME, now + 0.25);
      themeGain.gain.setValueAtTime(THEME_DUCK_VOLUME, now + Math.max(0.3, dur - 0.45));
      themeGain.gain.linearRampToValueAtTime(THEME_VOLUME, now + dur);

      const source = ctx.createBufferSource();
      source.buffer = buffer;
      source.connect(env);
      screamSource = source;
      toggle?.setAttribute("data-r2d2", "true");

      source.addEventListener("ended", () => {
        try { env.disconnect(); } catch {}
        if (screamSource === source) {
          screamSource = null;
          toggle?.removeAttribute("data-r2d2");
          if (isPlaying()) scheduleNextScream();
        }
      });
      source.start(now);
    } catch {
      scheduleNextScream();
    }
  }

  function resumePlayback() {
    if (!soundEnabled) return;
    if (useFallback) {
      startFallbackPlayback();
      return;
    }
    const context = ensureContext();
    if (!context) {
      startFallbackPlayback();
      return;
    }
    if (context.state !== "running") {
      context.resume().catch(() => {});
    }
    ensureThemePlaying();
    if (context.state === "running" && themeSource && screamTimer === null && !screamSource) {
      scheduleNextScream();
    }
  }

  function pausePlayback() {
    clearScreamTimer();
    stopActiveScream();
    if (useFallback) {
      fallbackTheme?.pause();
    } else if (ctx && ctx.state === "running") {
      ctx.suspend().catch(() => {});
    }
    updateButton();
  }

  function onUnlockGesture(event) {
    if (event.target?.closest?.("#sound-toggle")) return;
    if (!soundEnabled) {
      detachUnlockListeners();
      return;
    }
    if (isPlaying()) {
      detachUnlockListeners();
      return;
    }
    resumePlayback();
  }

  function attachUnlockListeners() {
    if (unlockAttached) return;
    unlockAttached = true;
    for (const type of UNLOCK_EVENTS) {
      document.addEventListener(type, onUnlockGesture, {passive: true});
    }
  }

  function detachUnlockListeners() {
    if (!unlockAttached) return;
    unlockAttached = false;
    for (const type of UNLOCK_EVENTS) {
      document.removeEventListener(type, onUnlockGesture);
    }
  }

  toggle?.addEventListener("click", () => {
    if (isPlaying()) {
      soundEnabled = false;
      detachUnlockListeners();
      pausePlayback();
    } else {
      soundEnabled = true;
      resumePlayback();
      updateButton();
    }
  });

  attachUnlockListeners();
  updateButton();

  setTimeout(() => {
    if (!soundEnabled) return;
    if (!useFallback) {
      loadThemeBuffer().catch(() => {});
      loadScreamBuffer().catch(() => {});
    }
    resumePlayback();
  }, 120);
}

const threeDecimals = new Intl.NumberFormat("pt-BR", {minimumFractionDigits: 3, maximumFractionDigits: 3});

function renderTargetSimulator() {
  const input = $("sim-votes");
  if (!input) return;
  const votes = Number(input.value);
  const fraction = votes / 10;
  const tie = votes === 5;
  const majority = votes > 5 ? 1 : 0;
  const alpha = 0.368;
  const targets = {
    soft: fraction,
    hard: tie ? null : majority,
    smooth: tie ? null : (majority === 1 ? 1 - alpha / 2 : alpha / 2),
  };
  $("sim-votes-label").textContent = `${votes} de 10 votos “sim” (${percentage.format(fraction)})`;
  $("sim-bars").innerHTML = names.map(name => {
    const val = targets[name];
    return `
      <div class="sim-card" style="--reg-color:${colors[name]}">
        <div class="sim-card-top">
          <span><i aria-hidden="true"></i>${name}</span>
          <strong>${val === null ? "—" : threeDecimals.format(val)}</strong>
        </div>
        <div class="score-bar" aria-hidden="true"><span style="width:${val === null ? 0 : val * 100}%"></span></div>
      </div>`;
  }).join("");
  $("sim-note").textContent = tie
    ? "Com 5 de 10 votos (fração 0,500), não há maioria estrita — essa galáxia é excluída pelo critério de elegibilidade do estudo."
    : votes === 10 || votes === 0
      ? `Em votação unânime (${votes}/10), soft e hard coincidem em ${threeDecimals.format(fraction)}, enquanto smooth ainda recua para ${threeDecimals.format(targets.smooth)}.`
      : `Com ${votes}/10, hard trata a galáxia como certeza absoluta (${threeDecimals.format(targets.hard)}), smooth fixa ${threeDecimals.format(targets.smooth)}, e soft acompanha exatamente ${threeDecimals.format(targets.soft)}.`;
}

function drawLossChart() {
  const lossData = study?.analysis?.loss;
  if (!lossData || $("metodo").hidden) return;
  const canvas = $("loss-chart");
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const ratio = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);

  const selected = $("loss-seed").value;
  const series = selected === "mean" ? lossData.mean : lossData.seeds[selected];
  const epochs = lossData.epochs;
  const allVals = names.flatMap(name => series[name]);
  const min = Math.floor(Math.min(...allVals) / 0.04) * 0.04;
  const max = Math.ceil(Math.max(...allVals) / 0.04) * 0.04;
  const left = 47, right = width - 16, top = 21, bottom = height - 33;
  const xAt = i => left + i * (right - left) / (epochs.length - 1);
  const yAt = value => bottom - ((value - min) / (max - min || 1)) * (bottom - top);

  ctx.font = '12px "Falling Sky", system-ui, sans-serif';
  ctx.textBaseline = "middle";
  ctx.textAlign = "right";
  ctx.lineWidth = 1;
  for (let value = min; value <= max + 1e-9; value += 0.04) {
    const y = yAt(value);
    ctx.strokeStyle = "#2c383a";
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(right, y);
    ctx.stroke();
    ctx.fillStyle = "#abb6b1";
    ctx.fillText(value.toFixed(2).replace(".", ","), left - 8, y);
  }
  ctx.textAlign = "center";
  ctx.fillStyle = "#abb6b1";
  [1, 5, 10, 15, 20].forEach(ep => ctx.fillText(String(ep), xAt(ep - 1), bottom + 20));
  if (lossHoverIndex !== null) {
    ctx.strokeStyle = "#60716b";
    ctx.beginPath();
    ctx.moveTo(xAt(lossHoverIndex), top);
    ctx.lineTo(xAt(lossHoverIndex), bottom);
    ctx.stroke();
  }
  names.forEach((name, n) => {
    ctx.strokeStyle = colors[name];
    ctx.lineWidth = 2;
    ctx.setLineDash(n === 1 ? [5, 4] : n === 2 ? [2, 4] : []);
    ctx.beginPath();
    series[name].forEach((value, i) => i ? ctx.lineTo(xAt(i), yAt(value)) : ctx.moveTo(xAt(i), yAt(value)));
    ctx.stroke();
    ctx.setLineDash([]);
    if (lossHoverIndex !== null) {
      ctx.fillStyle = colors[name];
      ctx.beginPath();
      ctx.arc(xAt(lossHoverIndex), yAt(series[name][lossHoverIndex]), 4.2, 0, Math.PI * 2);
      ctx.fill();
    }
  });
}

function setupMethodView() {
  renderTargetSimulator();
  $("sim-votes").addEventListener("input", renderTargetSimulator);

  const analysis = study?.analysis;
  if (!analysis) return;
  const {cohorts, voting, generalization, loss} = analysis;
  if (cohorts?.teste && cohorts?.validacao) {
    const total = cohorts.treino.n + cohorts.validacao.n + cohorts.teste.n;
    $("kpi-total").textContent = number.format(total);
    $("kpi-train").textContent = number.format(cohorts.treino.n);
    $("kpi-val").textContent = number.format(cohorts.validacao.n);
    $("kpi-test").textContent = number.format(cohorts.teste.n);
    $("cohorts-meta").textContent =
      `No teste oficial, a mediana é de ${cohorts.teste.medianVotes} votos por galáxia (IIQ ${cohorts.teste.q1Votes}–${cohorts.teste.q3Votes}); na validação, ${cohorts.validacao.medianVotes} votos (IIQ ${cohorts.validacao.q1Votes}–${cohorts.validacao.q3Votes}).`;
  }
  if (voting) {
    const groups = [
      {title: "Por margem de consenso (|fração − 0,50|)", rows: voting.margem},
      {title: "Por volume de votos por galáxia", rows: voting.faixa_votos},
    ];
    const maxTotal = Math.max(...groups.flatMap(g => g.rows.map(r => r.total)), 1);
    $("voting-profile").innerHTML = groups.map(group => `
      <div>
        <p class="vote-group-title">${group.title}</p>
        <div class="vote-rows">
          ${group.rows.map(row => {
            const widthPct = (row.total / maxTotal) * 100;
            const posPct = (row.pos / row.total) * 100;
            const negPct = 100 - posPct;
            return `
              <div class="vote-row">
                <span class="vote-row-label">${row.label}</span>
                <div class="vote-bar" title="${number.format(row.pos)} com braços e ${number.format(row.neg)} sem braços">
                  <span class="vote-bar-pos" style="width:${(widthPct * posPct / 100).toFixed(1)}%"></span>
                  <span class="vote-bar-neg" style="width:${(widthPct * negPct / 100).toFixed(1)}%"></span>
                </div>
                <span class="vote-row-count">${number.format(row.total)}</span>
              </div>`;
          }).join("")}
        </div>
      </div>`).join("");
  }
  if (generalization) {
    $("generalization-bars").innerHTML = names.map(name => {
      const g = generalization[name];
      const gap = (g.train - g.val) * 100;
      const rows = [
        {label: "Treino", val: g.train, op: 0.65},
        {label: "Validação", val: g.val, op: 0.8},
        {label: "Teste", val: g.test, op: 1},
      ];
      return `
        <div class="gen-group" style="--reg-color:${colors[name]}">
          <div class="gen-group-head">
            <strong>${captions[name]}</strong>
            <span>treino − val: +${gap.toFixed(2).replace(".", ",")} p.p.</span>
          </div>
          ${rows.map(r => `
            <div class="gen-row">
              <span>${r.label}</span>
              <div class="gen-track"><span style="width:${(r.val * 100).toFixed(1)}%;opacity:${r.op}"></span></div>
              <em>${fixed.format(r.val)}</em>
            </div>`).join("")}
        </div>`;
    }).join("");
  }
  if (loss) {
    $("loss-legend").innerHTML = names.map(name => `<span class="legend-key" style="--reg-color:${colors[name]}">${name}</span>`).join("");
    $("loss-seed").addEventListener("change", () => {
      lossHoverIndex = null;
      $("loss-value").textContent = "";
      drawLossChart();
    });
    $("loss-chart").addEventListener("pointermove", event => {
      const width = $("loss-chart").clientWidth;
      const x = event.clientX - $("loss-chart").getBoundingClientRect().left;
      const last = loss.epochs.length - 1;
      const idx = Math.max(0, Math.min(last, Math.round((x - 47) * last / (width - 63))));
      if (lossHoverIndex === idx) return;
      lossHoverIndex = idx;
      const sel = $("loss-seed").value;
      const ser = sel === "mean" ? loss.mean : loss.seeds[sel];
      const txt = names.map(name => `${name} ${fixed.format(ser[name][idx])}`);
      $("loss-value").textContent = `Época ${loss.epochs[idx]}: ${txt.join(", ")}`;
      drawLossChart();
    });
    $("loss-chart").addEventListener("pointerleave", () => {
      lossHoverIndex = null;
      $("loss-value").textContent = "";
      drawLossChart();
    });
    new ResizeObserver(drawLossChart).observe($("loss-chart-wrap"));
  }
}

function route(event) {
  const hash = location.hash;
  const active = hash === "#resultados" ? "resultados" : hash === "#metodo" ? "metodo" : "classificar";
  for (const page of ["classificar", "metodo", "resultados"]) $(page).hidden = page !== active;
  for (const link of document.querySelectorAll("[data-nav]")) {
    if (link.dataset.nav === active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  window.scrollTo({top: 0, behavior: "instant"});
  if (event) {
    const titleId = active === "resultados" ? "results-title" : active === "metodo" ? "method-title" : "classify-title";
    $(titleId).focus({preventScroll: true});
  }
  if (active === "resultados") {
    requestAnimationFrame(() => {
      drawChart();
      drawCalibrationChart();
      drawThresholdChart();
    });
  }
  if (active === "metodo") requestAnimationFrame(drawLossChart);
}

async function loadStudy() {
  if (staticMode) {
    const response = await fetch("data/results.json");
    if (!response.ok) throw new Error();
    return response.json();
  }
  try {
    const response = await fetch("/api/results");
    if (response.ok) return response.json();
  } catch {}
  const fallback = await fetch("data/results.json");
  if (!fallback.ok) throw new Error();
  staticMode = true;
  return fallback.json();
}

async function start() {
  setupHero();
  setupAudio();
  setupSelects();
  setupClassifier();
  window.addEventListener("hashchange", route);
  route();
  try {
    study = await loadStudy();
    setupQuickSamples();
    setupMethodView();
    setupDashboard();
    setupAnalysisPanels();
    setupExamples();
    document.querySelector(".dashboard").hidden = false;
    drawChart();
    drawCalibrationChart();
    drawThresholdChart();
  } catch (error) {
    status("study-summary", "Não foi possível carregar os resultados. Abra o endereço exibido pelo comando da demo.", true);
  }
}

start();
