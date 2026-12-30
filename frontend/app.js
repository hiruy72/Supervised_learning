const number = (value) => Number(value).toFixed(3);
const percent = (value) => `${(Number(value) * 100).toFixed(1)}%`;
const titleCase = (value) => value.charAt(0).toUpperCase() + value.slice(1);
const chartStates = new WeakMap();

function makeTable(headers, rows, selectedPredicate) {
  const table = document.createElement("table");
  const head = document.createElement("thead");
  head.innerHTML = `<tr>${headers.map((item) => `<th>${item.label}</th>`).join("")}</tr>`;
  table.append(head);
  const body = document.createElement("tbody");
  rows.forEach((row) => {
    const tr = document.createElement("tr");
    if (selectedPredicate && selectedPredicate(row)) tr.className = "selected";
    tr.innerHTML = headers.map((item) => {
      const value = item.key === "score" ? number(row[item.value]) : row[item.key];
      return `<td>${value}</td>`;
    }).join("");
    body.append(tr);
  });
  table.append(body);
  return table;
}

function renderSummary(data) {
  const cards = document.getElementById("summary-cards");
  data.test.forEach((result) => {
    const selected = result.settings;
    const card = document.createElement("article");
    card.className = `model-card ${result.model.toLowerCase()}`;
    const configuration = result.model === "KNN"
      ? `${titleCase(selected.metric)} distance <span>·</span> K = ${selected.k}`
      : `${titleCase(selected.activation)} <span>·</span> η ${selected.learning_rate} <span>·</span> ${selected.epochs} epochs`;
    card.innerHTML = `
      <div class="model-card-head">
        <div class="model-name"><span class="model-dot ${result.model === "KNN" ? "blue-bg" : "orange-bg"}"></span>
          <span>${result.model === "KNN" ? "K-Nearest Neighbors" : "Linear classifier"}</span></div>
        <span class="selection-badge">VALIDATION SELECTED</span>
      </div>
      <div class="model-score"><strong>${percent(result.f1)}</strong><span>test F1 score</span></div>
      <p class="model-config">${configuration}</p>
      <div class="mini-metrics">
        <div><span>Accuracy</span><strong>${percent(result.accuracy)}</strong></div>
        <div><span>Precision</span><strong>${percent(result.precision)}</strong></div>
        <div><span>Recall</span><strong>${percent(result.recall)}</strong></div>
      </div>`;
    cards.append(card);
  });
  const d = data.dataset;
  document.getElementById("dataset-meta").innerHTML =
    `<span class="meta-chip">${d.samples} examples</span><span class="meta-chip">${d.features} features</span><span class="meta-chip">${d.train_size} development&nbsp; / &nbsp;${d.cross_validation_folds}-fold CV&nbsp; / &nbsp;${d.test_size} test</span><span class="meta-chip">Seed ${d.seed}</span>`;
  const winner = data.test.reduce((best, item) => item.f1 > best.f1 ? item : best);
  const runnerUp = data.test.find((item) => item !== winner);
  const gap = winner.f1 - runnerUp.f1;
  document.getElementById("hero-insight").innerHTML = `
    <span class="insight-label">TOP TEST F1</span>
    <strong>${percent(winner.f1)}</strong>
    <span class="insight-model">${winner.model} classifier</span>
    <span class="insight-divider"></span>
    <span class="insight-note">${(gap * 100).toFixed(1)} percentage points ahead of ${runnerUp.model} on this split</span>`;
}

function drawChart(data, metric) {
  const canvas = document.getElementById("validation-chart");
  const previousState = chartStates.get(canvas);
  if (previousState && previousState.frame) cancelAnimationFrame(previousState.frame);
  const ctx = canvas.getContext("2d");
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  const padding = { top: 12, right: 12, bottom: 32, left: 38 };
  const chartW = width - padding.left - padding.right;
  const chartH = height - padding.top - padding.bottom;
  const selectedValidation = [
    data.knn_validation.find((row) =>
      row.metric === data.selected.knn.metric && row.k === data.selected.knn.k),
    data.linear_validation.find((row) =>
      row.activation === data.selected.linear.activation &&
      row.learning_rate === data.selected.linear.learning_rate &&
      row.epochs === data.selected.linear.epochs),
  ];
  const groups = data.test.map((test, index) => ({
    name: test.model,
    validation: selectedValidation[index][metric],
    test: test[metric],
  }));
  const scaleY = (value) => padding.top + chartH * (1 - value);
  const groupWidth = chartW / groups.length;
  const barWidth = Math.min(38, groupWidth * 0.24);
  const bars = [];
  groups.forEach((group, index) => {
    const center = padding.left + groupWidth * (index + 0.5);
    bars.push(
      { value: group.validation, color: "#536df1", x: center - barWidth - 3, label: "Validation", model: group.name },
      { value: group.test, color: "#ef8954", x: center + 3, label: "Held-out test", model: group.name },
    );
  });

  const state = { bars, padding, barWidth, chartHeight: height, scaleY, hoverIndex: -1, frame: 0, draw: null };
  const draw = (progress) => {
    ctx.clearRect(0, 0, width, height);
    ctx.font = "10px system-ui";
    ctx.strokeStyle = "#e9edf3";
    ctx.fillStyle = "#8994a6";
    ctx.textAlign = "left";
    for (let i = 0; i <= 5; i += 1) {
      const value = 1 - i / 5;
      const y = scaleY(value);
      ctx.beginPath(); ctx.moveTo(padding.left, y); ctx.lineTo(width - padding.right, y); ctx.stroke();
      ctx.fillText(value.toFixed(2), 3, y + 4);
    }

    bars.forEach((bar, index) => {
      const animatedValue = bar.value * progress;
      const y = scaleY(animatedValue);
      const isHovered = state.hoverIndex === index;
      const barHeight = chartH * animatedValue;
      ctx.fillStyle = isHovered ? (bar.label === "Validation" ? "#354dc9" : "#cf6d3d") : bar.color;
      ctx.beginPath();
      ctx.roundRect(bar.x - (isHovered ? 1 : 0), y, barWidth + (isHovered ? 2 : 0), barHeight, 5);
      ctx.fill();
      ctx.fillStyle = "#46536a";
      ctx.textAlign = "center";
      ctx.fillText(number(bar.value), bar.x + barWidth / 2, y - 6);
    });

    groups.forEach((group, index) => {
      const center = padding.left + groupWidth * (index + 0.5);
      ctx.fillStyle = "#68768a";
      ctx.textAlign = "center";
      ctx.fillText(group.name, center, height - 8);
    });

    if (state.hoverIndex >= 0 && progress >= 1) {
      const bar = bars[state.hoverIndex];
      const tipText = `${bar.model} · ${bar.label}: ${number(bar.value)}`;
      ctx.font = "11px system-ui";
      const tipWidth = ctx.measureText(tipText).width + 20;
      const tipX = Math.max(padding.left, Math.min(width - padding.right - tipWidth, bar.x + barWidth / 2 - tipWidth / 2));
      const tipY = Math.max(2, scaleY(bar.value) - 36);
      ctx.fillStyle = "#18243a";
      ctx.beginPath();
      ctx.roundRect(tipX, tipY, tipWidth, 26, 7);
      ctx.fill();
      ctx.fillStyle = "#fff";
      ctx.textAlign = "center";
      ctx.fillText(tipText, tipX + tipWidth / 2, tipY + 17);
    }
  };
  state.draw = () => draw(1);
  chartStates.set(canvas, state);

  if (!canvas.dataset.interactive) {
    canvas.dataset.interactive = "true";
    canvas.addEventListener("pointermove", (event) => {
      const current = chartStates.get(canvas);
      const bounds = canvas.getBoundingClientRect();
      const x = event.clientX - bounds.left;
      const y = event.clientY - bounds.top;
      current.hoverIndex = current.bars.findIndex((bar) =>
        x >= bar.x - 4 && x <= bar.x + current.barWidth + 4 &&
        y >= current.scaleY(bar.value) - 3 && y <= current.chartHeight - current.padding.bottom);
      canvas.style.cursor = current.hoverIndex >= 0 ? "pointer" : "crosshair";
      current.draw();
    });
    canvas.addEventListener("pointerleave", () => {
      const current = chartStates.get(canvas);
      current.hoverIndex = -1;
      current.draw();
    });
    canvas.addEventListener("keydown", (event) => {
      const current = chartStates.get(canvas);
      if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
        event.preventDefault();
        const direction = event.key === "ArrowRight" ? 1 : -1;
        current.hoverIndex = (current.hoverIndex + direction + current.bars.length) % current.bars.length;
        current.draw();
      } else if (event.key === "Escape") {
        current.hoverIndex = -1;
        current.draw();
      }
    });
  }

  const start = performance.now();
  const animate = (now) => {
    const elapsed = Math.min((now - start) / 420, 1);
    const eased = 1 - (1 - elapsed) ** 3;
    draw(eased);
    if (elapsed < 1) state.frame = requestAnimationFrame(animate);
    else state.frame = 0;
  };
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    draw(1);
  } else {
    state.frame = requestAnimationFrame(animate);
  }
}

function render(data) {
  renderSummary(data);
  const knnSelected = data.selected.knn;
  const linearSelected = data.selected.linear;
  document.getElementById("knn-table").replaceChildren(makeTable(
    [{ key: "metric", label: "Distance" }, { key: "k", label: "K" },
      { key: "accuracy", label: "Accuracy" }, { key: "f1", label: "F1" }],
    data.knn_validation,
    (row) => row.metric === knnSelected.metric && row.k === knnSelected.k,
  ));
  document.getElementById("linear-table").replaceChildren(makeTable(
    [{ key: "activation", label: "Activation" }, { key: "learning_rate", label: "Rate" },
      { key: "epochs", label: "Epochs" }, { key: "accuracy", label: "Accuracy" }, { key: "f1", label: "F1" }],
    data.linear_validation,
    (row) => row.activation === linearSelected.activation &&
      row.learning_rate === linearSelected.learning_rate && row.epochs === linearSelected.epochs,
  ));
  document.getElementById("test-table").replaceChildren(makeTable(
    [{ key: "model", label: "Model" }, { key: "accuracy", label: "Accuracy" },
      { key: "precision", label: "Precision" }, { key: "recall", label: "Recall" }, { key: "f1", label: "F1" }],
    data.test.map((row) => ({ ...row, accuracy: number(row.accuracy), precision: number(row.precision),
      recall: number(row.recall), f1: number(row.f1) })),
  ));
  const matrices = document.getElementById("matrices");
  data.test.forEach((result) => {
    const card = document.createElement("div");
    card.className = "matrix";
    card.innerHTML = `<h3>${result.model} confusion matrix</h3>
      <table><thead><tr><th>Actual \\ Predicted</th><th>Benign (0)</th><th>Malignant (1)</th></tr></thead>
      <tbody><tr><th>Benign (0)</th><td>${result.confusion_matrix[0][0]}</td><td>${result.confusion_matrix[0][1]}</td></tr>
      <tr><th>Malignant (1)</th><td>${result.confusion_matrix[1][0]}</td><td>${result.confusion_matrix[1][1]}</td></tr></tbody></table>`;
    matrices.append(card);
  });
  const metricSelect = document.getElementById("metric-select");
  drawChart(data, metricSelect.value);
  metricSelect.addEventListener("change", (event) => drawChart(data, event.target.value));
  window.addEventListener("resize", () => drawChart(data, metricSelect.value));
}

fetch("/results/experiment.json")
  .then((response) => {
    if (!response.ok) throw new Error(`Could not load experiment data (${response.status})`);
    return response.json();
  })
  .then(render)
  .catch((error) => {
    document.querySelector("main").insertAdjacentHTML("beforeend",
      `<section class="panel"><strong>Dashboard data unavailable.</strong><p>${error.message}. Run the experiment first and serve the project root.</p></section>`);
  });
