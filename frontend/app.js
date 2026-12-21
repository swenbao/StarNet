const $ = (id) => document.getElementById(id);
const fmt = (number, digits = 2) => number.toFixed(digits);
const percent = (fraction, digits = 2) => `${fmt(fraction * 100, digits)}%`;
const pp = (fraction) => `${fraction >= 0 ? "+" : ""}${fmt(fraction * 100)} 個百分點`;
const names = {add: "加法", mul: "乘法"};
const variantName = (key) => `StarNet-${key.toUpperCase()}`;
const bounded = (number, min, max) => Math.min(max, Math.max(min, number));

function node(tag, label, className) {
  const element = document.createElement(tag);
  if (label !== undefined) element.textContent = label;
  if (className) element.className = className;
  return element;
}

function selectButton(container, value) {
  for (const button of container.querySelectorAll("button[data-value]")) {
    button.setAttribute("aria-pressed", String(button.dataset.value === value));
  }
}

function toggleGroup(id, update) {
  const container = $(id);
  container.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-value]");
    if (!button) return;
    selectButton(container, button.dataset.value);
    update(button.dataset.value);
  });
}

async function loadJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

function operationExplorer() {
  let mode = "mul";
  function update() {
    const x = Number($("x1").value);
    const y = Number($("x2").value);
    const a = x + 2 * y;
    const b = 2 * x - y;
    $("x1-out").value = fmt(x, 1);
    $("x2-out").value = fmt(y, 1);
    $("projection-a").textContent = fmt(a);
    $("projection-b").textContent = fmt(b);
    $("projection-out").textContent = fmt(mode === "mul" ? a * b : a + b);
    $("operation-symbol").textContent = mode === "mul" ? "×" : "+";
    $("expansion").replaceChildren(...(mode === "mul"
      ? ["2x₁² + ", node("mark", "3x₁x₂"), " − 2x₂²"] : ["3x₁ + x₂"]));
    $("expansion-note").textContent = mode === "mul"
      ? "交叉項 x₁x₂ 讓單一輸出同時取決於兩個輸入的乘積。這些二次項隱含在運算中，輸出仍只有一個值。"
      : "兩個線性投影相加仍是線性函數。在這個例子中，x₁ 和 x₂ 各自獨立貢獻。";
  }
  toggleGroup("operator", (value) => { mode = value; update(); });
  for (const id of ["x1", "x2"]) $(id).addEventListener("input", update);
  update();
}

function boundaries(data) {
  const [width, height] = data.grid;
  const [left, right, bottom, top] = data.bounds;
  const colors = ["#eadcfb", "#f9ddc9"];
  const pointColors = ["#6240a1", "#a74721"];
  const operations = ["add", "mul"];
  let mode = "compare";
  let pointer = null;
  let surfaces = [];
  const valAt = (operation, ix, iy) => Number(data.models[operation].cells[iy * width + ix]);

  function paint(surface) {
    const {canvas, operation} = surface;
    const {width: cw, height: ch} = canvas;
    const context = canvas.getContext("2d");
    context.drawImage(surface.background, 0, 0);
    if ($("boundary-points").checked) {
      for (const [x, y, target] of data.points) {
        context.beginPath();
        context.arc((x - left) * cw / (right - left), (top - y) * ch / (top - bottom), 4.1, 0, Math.PI * 2);
        context.fillStyle = pointColors[target];
        context.fill();
        context.strokeStyle = "#fffcff";
        context.lineWidth = 1.2;
        context.stroke();
      }
    }
    if (pointer) {
      const [ix, iy] = pointer;
      context.strokeStyle = "#20172d";
      context.lineWidth = 1.6;
      context.strokeRect((ix + .5) * cw / width - 7, (iy + .5) * ch / height - 7, 14, 14);
    }
    canvas.dataset.mode = operation;
  }

  function render() {
    for (const surface of surfaces) paint(surface);
    if (!pointer) return;
    const [ix, iy] = pointer;
    const x = left + (ix + .5) * (right - left) / width;
    const y = top - (iy + .5) * (top - bottom) / height;
    $("moon-probe").textContent = `(${fmt(x)}, ${fmt(y)})　加法 → 類別 ${valAt("add", ix, iy)}　·　乘法 → 類別 ${valAt("mul", ix, iy)}`;
  }

  function surface(operation, title) {
    const canvas = node("canvas");
    canvas.width = 600;
    canvas.height = 360;
    canvas.tabIndex = 0;
    canvas.setAttribute("aria-label", `${title}。使用方向鍵移動座標。`);
    const background = node("canvas");
    background.width = canvas.width;
    background.height = canvas.height;
    const ctx = background.getContext("2d");
    const w = canvas.width / width;
    const h = canvas.height / height;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const add = valAt("add", x, y);
        const mul = valAt("mul", x, y);
        ctx.fillStyle = operation === "difference"
          ? (add === mul ? "#eeecea" : "#9d78c8")
          : colors[operation === "add" ? add : mul];
        ctx.fillRect(x * w, y * h, w, h);
      }
    }
    function probe(event) {
      const rect = canvas.getBoundingClientRect();
      pointer = [bounded(Math.floor((event.clientX - rect.left) * width / rect.width), 0, width - 1),
        bounded(Math.floor((event.clientY - rect.top) * height / rect.height), 0, height - 1)];
      render();
    }
    canvas.addEventListener("pointermove", probe);
    canvas.addEventListener("pointerdown", probe);
    canvas.addEventListener("keydown", (event) => {
      const offset = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[event.key];
      if (!offset) return;
      event.preventDefault();
      const [x, y] = pointer || [Math.floor(width / 2), Math.floor(height / 2)];
      pointer = [bounded(x + offset[0], 0, width - 1), bounded(y + offset[1], 0, height - 1)];
      render();
    });
    const caption = node("figcaption");
    caption.append(node("span", operation === "difference" ? "紫色＝預測相異　灰色＝預測相同" : "紫＝類別 0　橘＝類別 1"));
    if (operation !== "difference") caption.append(node("strong", `Holdout ${percent(data.models[operation].holdout_accuracy, 1)}`));
    const figure = node("figure", undefined, "card plot-card");
    figure.append(node("h3", title), canvas, caption);
    return {canvas, background, operation, figure};
  }

  function layout() {
    surfaces = mode === "compare" ? operations.map((op) => surface(op, names[op])) : [surface("difference", "模型預測相異的位置")];
    $("moon-grid").replaceChildren(...surfaces.map((item) => item.figure));
    render();
  }

  toggleGroup("boundary-mode", (value) => { mode = value; layout(); });
  $("boundary-points").addEventListener("change", render);
  $("moon-notes").textContent =
    `訓練 ${data.dataset.training} 點，holdout ${data.dataset.holdout.toLocaleString()} 點，noise ${data.dataset.noise}，seed ${data.seed}，${data.epochs} epochs。這組條件下，乘法的訓練準確率較高，holdout 則是加法較高。`;
  layout();
}

function architecture(data, cpuData) {
  let variant = "s1";
  let stage = "stage1";
  const stages = [["stem", "Stem"], ["stage1", "Stage 1"], ["stage2", "Stage 2"],
    ["stage3", "Stage 3"], ["stage4", "Stage 4"], ["logits", "Head"]];
  const shape = (dims) => dims.join(" × ");
  const fmtMs = (stats) => `${fmt(stats.median)} / ${fmt(stats.p95)} ms`;

  function stageDetails(trace) {
    selectButton($("stage-flow"), stage);
    const dims = shape(trace.shapes[stage]);
    if (stage === "stem") {
      $("stage-detail").textContent = `輸入 ${shape(trace.shapes.input)} → Conv 3×3（stride 2）+ BN → ReLU6 → ${dims}`;
    } else if (stage === "logits") {
      $("stage-detail").textContent = `BatchNorm → Global Average Pooling ${shape(trace.shapes.pool)} → classifier ${dims}`;
    } else {
      const index = Number(stage.at(-1)) - 1;
      $("stage-detail").textContent = `Conv 3×3（stride 2）+ BN 降採樣 → ${trace.stage_depths[index]} 個 Star Blocks → ${dims}`;
    }
  }

  function plotFeature(values, label) {
    const canvas = node("canvas");
    canvas.width = values[0].length;
    canvas.height = values.length;
    canvas.setAttribute("aria-label", label);
    const max = Math.max(...values.flat().map(Math.abs)) || 1;
    const ctx = canvas.getContext("2d");
    values.forEach((row, y) => row.forEach((value, x) => {
      const strength = Math.abs(value) / max;
      const end = value < 0 ? [88, 52, 148] : [173, 65, 26];
      ctx.fillStyle = `rgb(${end.map((target, i) => Math.round([247, 242, 251][i] * (1 - strength) + target * strength)).join(",")})`;
      ctx.fillRect(x, y, 1, 1);
    }));
    const figure = node("figure");
    figure.append(canvas, node("figcaption", `${label} · ±${fmt(max, 3)}`));
    return figure;
  }

  function features() {
    const {trace} = data.models[variant];
    const map = trace.feature_maps[Number($("channel").value)];
    $("feature-maps").replaceChildren(
      ...[["branch_a", "A · ReLU6(f₁)"], ["branch_b", "B · f₂"], ["product", "A × B · 逐元素乘積"]]
        .map(([key, title]) => plotFeature(map.pooled[key], title))
    );
    const p = map.center;
    $("feature-probe").textContent = `張量 ${shape(trace.shapes.product)}　｜　中心 [${trace.center_index_yx.join(", ")}]　${fmt(p.branch_a, 4)} × ${fmt(p.branch_b, 4)} ≈ ${fmt(p.product, 4)}`;
  }

  function modelView() {
    const {trace} = data.models[variant];
    $("stage-flow").replaceChildren(...stages.map(([key, title]) => {
      const button = node("button");
      button.type = "button";
      button.dataset.value = key;
      button.append(node("strong", title), node("small", shape(trace.shapes[key].slice(1))));
      return button;
    }));
    $("channel").replaceChildren(...trace.feature_maps.map((item, i) => new Option(`Channel ${item.channel}`, i)));
    stageDetails(trace);
    features();
  }

  toggleGroup("architecture-variant", (value) => { variant = value; modelView(); });
  toggleGroup("stage-flow", (value) => { stage = value; stageDetails(data.models[variant].trace); });
  $("channel").addEventListener("change", features);
  for (const [key, model] of [...Object.entries(data.models), ...Object.entries(cpuData.models)]) {
    const {benchmark: bench} = model;
    const row = node("tr");
    const label = node("th", `${variantName(key)} · ${model.device.replace("NVIDIA GeForce ", "")}`);
    label.scope = "row";
    row.append(label, ...[model.parameters.toLocaleString(), fmtMs(bench.model_ms), fmtMs(bench.end_to_end_ms),
      bench.peak_allocated_mib === null ? "—" : `${fmt(bench.peak_allocated_mib, 1)} MiB`].map((item) => node("td", item)));
    $("benchmark-body").append(row);
  }
  const gpu = data.models.s1.benchmark;
  const cpu = cpuData.models.s1.benchmark;
  $("benchmark-note").textContent = `FP32，batch 1，224×224。GPU warm-up ${gpu.warmup} 次、量測 ${gpu.repeats} 次並同步 CUDA。CPU warm-up ${cpu.warmup} 次、量測 ${cpu.repeats} 次。端到端包含解碼、前處理與 Top-5，計時在 Python 程序內。`;
  modelView();
}

function ablation(data) {
  let metric = "val_accuracy";
  const operations = ["add", "mul"];
  const canvas = $("learning-chart");
  const canvasColors = {add: "#a74721", mul: "#5f39a2"};
  let plotBounds;
  const seeds = data.runs.map((run) => run.summary.config.seed);
  const config = data.runs[0].summary.config;
  const epochs = config.epochs;
  $("epoch").max = epochs;
  $("epoch").value = epochs;
  for (const seed of seeds) $("run-seed").append(new Option(`Seed ${seed}`, seed));
  $("cifar-config").textContent =
    `${data.runs[0].summary.device} · ${epochs} epochs · batch ${config.batch_size} · ${config.precision.toUpperCase()} · AdamW + cosine。45,000 訓練、5,000 驗證、10,000 測試。以最佳驗證 Top-1 選取 checkpoint。`;

  for (const run of data.runs) {
    const {summary} = run;
    const add = summary.models.add.test.accuracy;
    const mul = summary.models.mul.test.accuracy;
    const row = node("tr");
    const link = node("a", "下載");
    link.href = `results/${run.csv}`;
    link.download = run.csv;
    const fileCell = node("td");
    fileCell.append(link);
    row.append(...[summary.config.seed, percent(add), percent(mul), pp(mul - add)].map((value) => node("td", value)), fileCell);
    $("cifar-table").append(row);
  }

  function average(values) {
    return values.reduce((sum, value) => sum + value, 0) / values.length;
  }

  function render() {
    const activeSeed = $("run-seed").value;
    const aggregate = activeSeed === "all";
    const runs = aggregate ? data.runs : data.runs.filter((run) => String(run.summary.config.seed) === activeSeed);
    const modelScores = Object.fromEntries(operations.map((op) => [op, average(runs.map((run) => run.summary.models[op].test.accuracy))]));
    const labels = [`加法測試 Top-1`, `乘法測試 Top-1`, "乘法 − 加法"];
    const values = [percent(modelScores.add), percent(modelScores.mul), pp(modelScores.mul - modelScores.add)];
    $("test-summary").replaceChildren(...labels.map((label, index) => {
      const card = node("article");
      card.append(node("p", label, "note"), node("strong", values[index]));
      const stats = data.statistics[["add", "mul", "delta"][index]];
      const qualifier = aggregate && stats.sd !== null
        ? `${runs.length} seeds · SD ${fmt(stats.sd * 100)} pp`
        : `Seed ${activeSeed}`;
      card.append(node("p", qualifier, "note"));
      return card;
    }));
    const curves = Object.fromEntries(operations.map((op) => [op, Array.from({length: epochs}, (_, index) => {
      const values = runs.map((run) => run.history.find((row) => row.operation === op && row.epoch === index + 1)[metric]);
      return {mean: average(values), min: Math.min(...values), max: Math.max(...values)};
    })]));
    const accuracy = metric === "val_accuracy";
    const epoch = Number($("epoch").value);
    const units = (value) => accuracy ? percent(value) : fmt(value, 3);
    $("epoch-label").value = String(epoch);
    $("epoch-detail").textContent = `Epoch ${epoch}　加法 ${units(curves.add[epoch - 1].mean)}　｜　乘法 ${units(curves.mul[epoch - 1].mean)}`;

    const {width, height} = canvas.getBoundingClientRect();
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const context = canvas.getContext("2d");
    context.scale(ratio, ratio);
    const margin = {left: 49, top: 20, right: 20, bottom: 34};
    const dx = width - margin.left - margin.right;
    const dy = height - margin.top - margin.bottom;
    plotBounds = {left: margin.left, width: dx};
    const max = accuracy ? 1 : Math.ceil(Math.max(...Object.values(curves).flat().map((item) => item.max)) * 2) / 2;
    const x = (i) => margin.left + dx * i / (epochs - 1);
    const y = (value) => margin.top + dy * (1 - value / max);
    context.font = "13px system-ui";
    context.fillStyle = "#625068";
    context.strokeStyle = "#ddd3e6";
    context.textBaseline = "middle";
    for (let level = 0; level <= 5; level++) {
      const value = level * max / 5;
      const py = y(value);
      context.beginPath();
      context.moveTo(margin.left, py);
      context.lineTo(width - margin.right, py);
      context.stroke();
      context.textAlign = "right";
      context.fillText(accuracy ? percent(value, 0) : fmt(value, 1), margin.left - 7, py);
    }
    context.textAlign = "center";
    for (const e of new Set([1, 5, 10, 15, epochs].filter((e) => e <= epochs))) {
      context.fillText(String(e), x(e - 1), height - 13);
    }
    for (const op of operations) {
      const curve = curves[op];
      if (aggregate) {
        context.beginPath();
        curve.forEach((item, index) => index === 0 ? context.moveTo(x(index), y(item.max)) : context.lineTo(x(index), y(item.max)));
        for (let index = curve.length - 1; index >= 0; index--) context.lineTo(x(index), y(curve[index].min));
        context.closePath();
        context.fillStyle = `${canvasColors[op]}2c`;
        context.fill();
      }
      context.beginPath();
      curve.forEach((item, index) => index === 0 ? context.moveTo(x(index), y(item.mean)) : context.lineTo(x(index), y(item.mean)));
      context.lineWidth = 2.4;
      context.strokeStyle = canvasColors[op];
      context.stroke();
    }
    const selectedX = x(epoch - 1);
    context.beginPath();
    context.setLineDash([4, 4]);
    context.moveTo(selectedX, margin.top);
    context.lineTo(selectedX, height - margin.bottom);
    context.lineWidth = 1;
    context.strokeStyle = "#695e77";
    context.stroke();
    context.setLineDash([]);
    for (const op of operations) {
      context.beginPath();
      context.arc(selectedX, y(curves[op][epoch - 1].mean), 4.5, 0, Math.PI * 2);
      context.fillStyle = canvasColors[op];
      context.fill();
    }
  }

  toggleGroup("metric", (value) => { metric = value; render(); });
  $("run-seed").addEventListener("change", render);
  $("epoch").addEventListener("input", render);
  canvas.addEventListener("pointerdown", (event) => {
    const pos = event.clientX - canvas.getBoundingClientRect().left - plotBounds.left;
    $("epoch").value = bounded(Math.round(pos * (epochs - 1) / plotBounds.width) + 1, 1, epochs);
    render();
  });
  new ResizeObserver(render).observe(canvas);
  render();
}

function inference(data) {
  const sampleLabels = Object.fromEntries(Object.entries(data.samples).map(([key, item]) => [key, item.name]));
  let sample = "chelsea";
  let file = null;
  let previewUrl = null;
  let requestId = 0;

  function showResults(result, isLive) {
    const list = $("predictions");
    list.replaceChildren(...result.predictions.map((prediction) => {
      const row = node("li");
      const label = node("div", undefined, "prediction-label");
      label.append(node("span", prediction.label), node("strong", percent(prediction.probability, 2)));
      const meter = node("span", undefined, "progress");
      const fill = node("span");
      fill.style.width = percent(prediction.probability, 3);
      meter.append(fill);
      meter.setAttribute("aria-hidden", "true");
      row.append(label, meter);
      return row;
    }));
    $("prediction-source").textContent = isLive ? "即時推論" : "離線實測備份";
    $("inference-status").textContent = `${variantName(result.variant)} · ${result.device} · ${result.precision}`;
    $("prediction-time").textContent =
      `單次模型 ${fmt(result.model_ms)} ms · 端到端 ${fmt(result.end_to_end_ms)} ms · 類別依 ImageNet-1k 順序。`;
  }

  function message(label, detail) {
    $("prediction-source").textContent = label;
    $("predictions").replaceChildren();
    $("inference-status").textContent = detail;
    $("prediction-time").textContent = "";
  }

  async function predict() {
    const id = ++requestId;
    const variant = $("inference-variant").value;
    message("運算中", "正在處理圖片…");
    if (file && file.size > 8 * 1024 * 1024) {
      message("無法推論", "圖片超過 8 MiB。");
      return;
    }
    try {
      const path = sample ? `api/samples/${sample}` : "api/predict";
      const response = await fetch(`${path}?variant=${variant}`, {
        ...(sample ? {} : {method: "POST", headers: {"Content-Type": "application/octet-stream"}, body: file}),
        signal: AbortSignal.timeout(20000),
      });
      if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        const detail = typeof error.detail === "string" && response.status !== 404 ? error.detail : null;
        throw new Error(detail || "即時服務目前無法使用。離線版可查看三張範例的實測結果。");
      }
      const result = await response.json();
      if (id === requestId) showResults(result, true);
    } catch (error) {
      if (id !== requestId) return;
      if (sample) {
        showResults(data.models[variant].predictions[sample], false);
      } else {
        message("無法推論", error.name === "TimeoutError" ? "即時推論逾時，請再選取圖片。" : error.message);
      }
    }
  }

  function updatePreview() {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = file ? URL.createObjectURL(file) : null;
    $("preview").src = previewUrl || `samples/${sample}.png`;
    $("preview").alt = file ? file.name : sampleLabels[sample];
  }

  toggleGroup("samples", (value) => {
    sample = value;
    file = null;
    $("image-file").value = "";
    updatePreview();
    predict();
  });
  $("image-file").addEventListener("change", (event) => {
    const [uploaded] = event.target.files;
    if (!uploaded) return;
    sample = null;
    file = uploaded;
    selectButton($("samples"), null);
    updatePreview();
    predict();
  });
  $("inference-variant").addEventListener("change", predict);
  predict();
}

function failed(target, error) {
  $(target).append(node("p", `無法載入實驗結果（${error.message}）。請透過本機 HTTP 服務開啟展示。`, "probe"));
}

operationExplorer();
loadJson("results/moons.json").then(boundaries).catch((error) => failed("moon-grid", error));
loadJson("results/cifar10.json").then(ablation).catch((error) => failed("test-summary", error));
const modelResults = loadJson("results/inference.json");
Promise.all([modelResults, loadJson("results/inference-cpu.json")])
  .then(([data, cpu]) => architecture(data, cpu)).catch((error) => failed("stage-flow", error));
modelResults.then(inference).catch((error) => failed("inference-status", error));
