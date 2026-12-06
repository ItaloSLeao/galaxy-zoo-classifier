"use strict";

let study;
const names = ["soft", "hard", "smooth"];
const captions = {
  soft: "Soft · votos por imagem",
  hard: "Hard · voto majoritário",
  smooth: "Smooth · suavização uniforme",
};
const colors = {soft: "#c4f2d3", hard: "#d6bd93", smooth: "#b6b9ec"};
const seeds = [42, 43, 44, 45, 46];
const $ = id => document.getElementById(id);
const number = new Intl.NumberFormat("pt-BR");
const fixed = new Intl.NumberFormat("pt-BR", {minimumFractionDigits: 4, maximumFractionDigits: 4});
const percentage = new Intl.NumberFormat("pt-BR", {style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1});
const className = value => value ? "Com braços espirais" : "Sem braços espirais";
const accessibleType = mode => ({f1: "F1-macro", pos: "Recall com braços", neg: "Recall sem braços"})[mode];

let pendingRequest = null;
let currentRequest = 0;
let currentImage = null;
let activeObjectUrl = null;
let imageVersion = 0;

function status(message, error = false) {
  $("status").textContent = message;
  $("status").classList.toggle("error", error);
}

function renderScores(logits) {
  $("model-scores").innerHTML = names.map((name, i) => {
    const score = logits ? 1 / (1 + Math.exp(-logits[i])) : null;
    return `
      <div class="score" style="--reg-color:${colors[name]}">
        <div class="score-top"><span class="score-name"><i aria-hidden="true"></i>${captions[name]}</span>
        <span class="score-value">${score === null ? "—" : percentage.format(score)}</span></div>
        <div class="score-bar" aria-hidden="true"><span style="width:${score === null ? 0 : score * 100}%"></span></div>
        <span class="score-label">${score === null ? "" : className(logits[i] >= 0)}</span>
      </div>`;
  }).join("");
}

async function predictCurrent() {
  if (!currentImage) return;
  pendingRequest?.abort();
  pendingRequest = new AbortController();
  const {signal} = pendingRequest;
  renderScores(null);
  status("Calculando as três previsões…");
  const request = ++currentRequest;
  const {source, file} = currentImage;
  const seed = $("infer-seed").value;

  try {
    let image = file;
    if (!image) {
      const sample = await fetch(source, {signal});
      if (!sample.ok) throw new Error("Não foi possível carregar a imagem de exemplo.");
      image = await sample.blob();
    }
    const response = await fetch("/api/predict?seed=" + encodeURIComponent(seed), {
      method: "POST", body: image, signal,
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Não foi possível classificar a imagem.");
    if (request !== currentRequest) return;
    renderScores(result.logits);
    status("Previsões atualizadas.");
  } catch (error) {
    if (request === currentRequest && error.name !== "AbortError") status(error.message, true);
  }
}

async function showImage(source, label, example = null, file = null) {
  const isObjectUrl = file !== null;
  pendingRequest?.abort();
  const version = ++imageVersion;
  ++currentRequest;
  status("Lendo a imagem…");
  const photo = new Image();
  photo.src = source;
  try {
    await photo.decode();
    if (version !== imageVersion) {
      if (isObjectUrl) URL.revokeObjectURL(source);
      return;
    }
    const width = photo.naturalWidth;
    const height = photo.naturalHeight;
    if (width * height > 25_000_000) {
      throw new Error("A imagem tem mais de 25 megapixels.");
    }
    currentImage = {source, file};
    if (activeObjectUrl) URL.revokeObjectURL(activeObjectUrl);
    activeObjectUrl = isObjectUrl ? source : null;

    $("photo").src = source;
    $("photo").alt = example ? example.label + " · imagem do teste Galaxy Zoo 2" : "Galáxia enviada para classificação";
    $("photo-label").textContent = example ? "Galaxy Zoo 2 · Teste oficial" : "Imagem enviada";
    $("photo-id").textContent = label;
    $("photo-id").title = label;
    $("dimensions").textContent = width + " × " + height + " px";
    $("vote-reference").hidden = !example;
    if (example) {
      const yes = Math.round(example.votes * example.fraction);
      $("vote-reference").textContent = `Votos “sim”: ${yes} de ${example.votes} (${percentage.format(example.fraction)}).`;
    }
    for (const button of $("examples").querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(example?.id === button.dataset.sampleId));
    }
    if (isObjectUrl) $("drop-zone").scrollIntoView({block: "start"});
    predictCurrent();
  } catch (error) {
    if (isObjectUrl) URL.revokeObjectURL(source);
    if (version === imageVersion) {
      status(error.message === "A imagem tem mais de 25 megapixels." ? error.message :
        "Não foi possível ler a imagem. Use um JPG, PNG ou WebP válido.", true);
    }
  }
}

function upload(file) {
  if (!file) return;
  if (file.size > 12_000_000 || !["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
    status("Escolha um JPG, PNG ou WebP com até 12 MB.", true);
    return;
  }
  showImage(URL.createObjectURL(file), file.name, null, file);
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
  for (const sample of study.samples) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "sample";
    button.dataset.sampleId = sample.id;
    button.setAttribute("aria-pressed", "false");
    const frame = document.createElement("span");
    frame.className = "sample-photo";
    const photo = document.createElement("img");
    photo.src = sample.image;
    photo.alt = "";
    frame.appendChild(photo);
    const label = document.createElement("span");
    label.textContent = sample.label;
    button.append(frame, label);
    button.addEventListener("click", () => showImage(sample.image, sample.id, sample));
    $("examples").appendChild(button);
  }
  $("infer-seed").addEventListener("change", predictCurrent);
  renderScores(null);
  const sample = study.samples[0];
  if (sample) showImage(sample.image, sample.id, sample);
  else status("Escolha um arquivo para classificar.");
}

function setupSelects() {
  for (const id of ["infer-seed", "matrix-seed"]) {
    $(id).replaceChildren(...seeds.map(seed => new Option(String(seed), String(seed))));
  }
}

let currentRegime = "soft";
let hoverIndex = null;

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
  $("matrix-summary").textContent = `F1-macro: ${fixed.format(result.f1)} · ${number.format(study.count)} imagens.`;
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
  if ($("resultados").hidden) return;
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
  ctx.font = "12px Geist, system-ui, sans-serif";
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

function setupDashboard() {
  const points = new Intl.NumberFormat("pt-BR", {
    minimumFractionDigits: 2, maximumFractionDigits: 2, signDisplay: "always",
  });
  const delta = study.means.soft - study.means.smooth;
  $("study-count").textContent = number.format(study.count);
  const unit = document.createElement("span");
  unit.textContent = " p.p.";
  $("effect-number").append(points.format(delta * 100), unit);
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
    $("chart-value").textContent = seed + " · " + names.map(name => `${name} ${format.format(study.results[seed][name][metric])}`).join(" · ");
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

function route() {
  const active = location.hash === "#resultados" ? "resultados" : "classificar";
  for (const page of ["classificar", "resultados"]) $(page).hidden = page !== active;
  for (const link of document.querySelectorAll("[data-nav]")) {
    if (link.dataset.nav === active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  window.scrollTo(0, 0);
  if (active === "resultados") requestAnimationFrame(drawChart);
}

async function start() {
  try {
    const response = await fetch("/api/results");
    if (!response.ok) throw new Error();
    study = await response.json();
    setupSelects();
    setupClassifier();
    setupDashboard();
    window.addEventListener("hashchange", route);
    route();
  } catch (error) {
    status("Não foi possível carregar o estudo. Abra o endereço exibido pelo comando da demo.", true);
  }
}

start();
