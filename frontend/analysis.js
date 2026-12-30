const formatPercent = (value) => `${(Number(value) * 100).toFixed(1)}%`;
const formatMetric = (value) => Number(value).toFixed(3);
const chartStates = new WeakMap();
const boundaryStates = new WeakMap();
let experiment;

function drawLineChart(canvas, categories, series, metricName) {
  const previous = chartStates.get(canvas);
  if (previous) {
    canvas.removeEventListener("pointermove", previous.pointerMove);
    canvas.removeEventListener("pointerleave", previous.pointerLeave);
  }
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const context = canvas.getContext("2d");
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  const padding = { top: 18, right: 18, bottom: 32, left: 38 };
  const chartWidth = width - padding.left - padding.right;
  const chartHeight = height - padding.top - padding.bottom;
  const allValues = series.flatMap((item) => item.values.map((point) => point.value));
  const low = Math.max(0, Math.floor((Math.min(...allValues) - 0.04) * 10) / 10);
  const high = Math.min(1, Math.ceil((Math.max(...allValues) + 0.025) * 10) / 10);
  const range = high > low ? high - low : 0.1;
  const xPosition = (index) => padding.left + chartWidth * index / Math.max(categories.length - 1, 1);
  const yPosition = (value) => padding.top + chartHeight * (high - value) / range;
  const points = series.flatMap((item) => item.values.map((point, index) => ({
    x: xPosition(index),
    y: yPosition(point.value),
    value: point.value,
    category: categories[index],
    series: item.name,
    color: item.color,
  })));
  const state = { points, hovered: null, draw: null, pointerMove: null, pointerLeave: null };

  state.draw = () => {
    context.clearRect(0, 0, width, height);
    context.font = "9px system-ui";
    context.textAlign = "right";
    context.strokeStyle = "#e9edf3";
    context.fillStyle = "#8994a6";
    for (let tick = 0; tick <= 4; tick += 1) {
      const value = low + range * tick / 4;
      const y = yPosition(value);
      context.beginPath();
      context.moveTo(padding.left, y);
      context.lineTo(width - padding.right, y);
      context.stroke();
      context.fillText(value.toFixed(2), padding.left - 7, y + 3);
    }

    series.forEach((item) => {
      const itemPoints = points.filter((point) => point.series === item.name);
      context.strokeStyle = item.color;
      context.lineWidth = 2;
      context.beginPath();
      itemPoints.forEach((point, index) => {
        if (index === 0) context.moveTo(point.x, point.y);
        else context.lineTo(point.x, point.y);
      });
      context.stroke();
      itemPoints.forEach((point) => {
        context.beginPath();
        context.fillStyle = "#fff";
        context.arc(point.x, point.y, state.hovered === point ? 5 : 4, 0, Math.PI * 2);
        context.fill();
        context.lineWidth = 2;
        context.strokeStyle = item.color;
        context.stroke();
      });
    });

    context.fillStyle = "#758197";
    context.textAlign = "center";
    categories.forEach((category, index) => {
      context.fillText(String(category), xPosition(index), height - 9);
    });

    if (state.hovered) {
      const text = `${state.hovered.series} · ${metricName}: ${formatMetric(state.hovered.value)}`;
      context.font = "10px system-ui";
      const tooltipWidth = context.measureText(text).width + 18;
      const tooltipX = Math.max(
        padding.left,
        Math.min(width - padding.right - tooltipWidth, state.hovered.x - tooltipWidth / 2),
      );
      const tooltipY = Math.max(2, state.hovered.y - 30);
      context.fillStyle = "#18243a";
      context.beginPath();
      context.roundRect(tooltipX, tooltipY, tooltipWidth, 23, 6);
      context.fill();
      context.fillStyle = "#fff";
      context.textAlign = "center";
      context.fillText(text, tooltipX + tooltipWidth / 2, tooltipY + 15);
    }
  };
  state.pointerMove = (event) => {
    const bounds = canvas.getBoundingClientRect();
    const x = event.clientX - bounds.left;
    const y = event.clientY - bounds.top;
    let nearest = null;
    let nearestDistance = 12;
    state.points.forEach((point) => {
      const distance = Math.hypot(point.x - x, point.y - y);
      if (distance < nearestDistance) {
        nearest = point;
        nearestDistance = distance;
      }
    });
    state.hovered = nearest;
    canvas.style.cursor = nearest ? "pointer" : "crosshair";
    state.draw();
  };
  state.pointerLeave = () => {
    state.hovered = null;
    state.draw();
  };
  canvas.addEventListener("pointermove", state.pointerMove);
  canvas.addEventListener("pointerleave", state.pointerLeave);
  chartStates.set(canvas, state);
  state.draw();
}

function renderErrors() {
  const modelFilter = document.getElementById("error-model").value;
  const kindFilter = document.getElementById("error-kind").value;
  const rows = experiment.analysis.misclassified.filter((error) =>
    (modelFilter === "all" || error.model === modelFilter) &&
    (kindFilter === "all" || error.error_type === kindFilter)
  );
  const counts = experiment.analysis.misclassified.reduce((summary, error) => {
    summary[`${error.model}-${error.error_type}`] =
      (summary[`${error.model}-${error.error_type}`] || 0) + 1;
    return summary;
  }, {});
  document.getElementById("error-summary").innerHTML = [
    ["KNN · false negatives", counts["KNN-False negative"] || 0, "false-negative"],
    ["KNN · false positives", counts["KNN-False positive"] || 0, "false-positive"],
    ["Linear · false negatives", counts["Linear-False negative"] || 0, "false-negative"],
    ["Linear · false positives", counts["Linear-False positive"] || 0, "false-positive"],
  ].map(([label, value, kind]) => `
    <div class="error-stat ${kind}"><span>${label}</span><strong>${value}</strong></div>`
  ).join("");

  const table = document.getElementById("error-table");
  if (!rows.length) {
    table.innerHTML = '<div class="empty-errors">No errors match these filters.</div>';
    return;
  }
  table.innerHTML = `
    <table><thead><tr><th>Case</th><th>Model</th><th>Error</th><th>Actual</th><th>Predicted</th><th>Mean radius</th><th>Mean texture</th></tr></thead>
    <tbody>${rows.map((error) => `
      <tr>
        <td>#${error.sample_id}</td><td>${error.model}</td>
        <td><span class="error-kind ${error.error_type === "False negative" ? "false-negative" : "false-positive"}">${error.error_type}</span></td>
        <td>${error.actual}</td><td>${error.predicted}</td>
        <td>${Number(error.mean_radius).toFixed(2)}</td><td>${Number(error.mean_texture).toFixed(2)}</td>
      </tr>`).join("")}
    </tbody></table>`;
}

function renderKnnTuning() {
  const metric = document.getElementById("knn-metric").value;
  const rows = experiment.knn_validation;
  const categories = [...new Set(rows.map((row) => row.k))].sort((a, b) => a - b);
  const series = [
    { name: "Euclidean", color: "#536df1" },
    { name: "Manhattan", color: "#ef8954" },
  ].map((item) => ({
    ...item,
    values: categories.map((k) => ({
      value: rows.find((row) => row.metric === item.name.toLowerCase() && row.k === k)[metric],
    })),
  }));
  drawLineChart(document.getElementById("knn-tuning-chart"), categories, series, metric);
}

function renderLinearTuning() {
  const rate = Number(document.getElementById("learning-rate").value);
  const rows = experiment.linear_validation.filter((row) => row.learning_rate === rate);
  const epochs = [...new Set(rows.map((row) => row.epochs))].sort((a, b) => a - b);
  const colors = {
    step: "#536df1",
    linear: "#9a74c8",
    sigmoid: "#ef8954",
    tanh: "#4bb891",
    relu: "#d2a52b",
    leaky_relu: "#3ea6b2",
    softsign: "#ba668e",
  };
  const series = Object.keys(colors).map((activation) => ({
    name: titleCase(activation.replaceAll("_", " ")),
    color: colors[activation],
    values: epochs.map((epoch) => ({
      value: rows.find((row) => row.activation === activation && row.epochs === epoch).f1,
    })),
  }));
  drawLineChart(document.getElementById("linear-tuning-chart"), epochs, series, "F1");
}

function titleCase(value) {
  return value.split(" ").map((word) =>
    word ? word.charAt(0).toUpperCase() + word.slice(1) : ""
  ).join(" ");
}

function drawActivationGraph(ranked, rows, thresholds) {
  const canvas = document.getElementById("activation-rank-chart");
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const context = canvas.getContext("2d");
  context.setTransform(ratio, 0, 0, ratio, 0, 0);

  const padding = { top: 22, right: 18, bottom: 52, left: 42 };
  const plotWidth = width - padding.left - padding.right;
  const plotHeight = height - padding.top - padding.bottom;
  const maxValue = 1;
  const colors = ["#536df1", "#ef8954", "#4bb891", "#d2a52b", "#3ea6b2", "#ba668e", "#9a74c8"];
  const slotWidth = plotWidth / ranked.length;
  const barWidth = Math.min(48, slotWidth * 0.58);
  const bars = [];

  context.clearRect(0, 0, width, height);
  context.font = "9px system-ui";
  context.textAlign = "right";
  context.fillStyle = "#8994a6";
  context.strokeStyle = "#e9edf3";
  for (let tick = 0; tick <= 5; tick += 1) {
    const value = tick / 5;
    const y = padding.top + plotHeight * (1 - value);
    context.beginPath();
    context.moveTo(padding.left, y);
    context.lineTo(width - padding.right, y);
    context.stroke();
    context.fillText(value.toFixed(1), padding.left - 7, y + 3);
  }

  ranked.forEach((activation, index) => {
    const value = rows[activation].f1;
    const barHeight = plotHeight * value / maxValue;
    const x = padding.left + slotWidth * index + (slotWidth - barWidth) / 2;
    const y = padding.top + plotHeight - barHeight;
    bars.push({ x, y, width: barWidth, height: barHeight, activation, value });

    context.fillStyle = colors[index];
    context.beginPath();
    context.roundRect(x, y, barWidth, barHeight, 5);
    context.fill();

    context.fillStyle = "#46536a";
    context.font = "10px system-ui";
    context.textAlign = "center";
    context.fillText(Number(value).toFixed(3), x + barWidth / 2, y - 7);
    context.fillStyle = "#68768a";
    context.font = "8px system-ui";
    context.fillText(titleCase(activation.replaceAll("_", " ")), x + barWidth / 2, height - 31);
    context.fillText(`threshold ${thresholds[activation]}`, x + barWidth / 2, height - 17);
  });

}

function renderActivationComparison() {
  const thresholds = {
    step: "0.0",
    linear: "0.0",
    sigmoid: "0.5",
    tanh: "0.0",
    relu: "0.5",
    leaky_relu: "0.0",
    softsign: "0.0",
  };
  const strengths = {
    step: "Hard binary choice",
    linear: "Preserves raw signed score",
    sigmoid: "Smooth 0–1 confidence",
    tanh: "Zero-centered smooth output",
    relu: "Sparse positive output",
    leaky_relu: "Keeps a small negative slope",
    softsign: "Smooth bounded output",
  };
  const limitations = {
    step: "No smooth gradient",
    linear: "No bounded activation",
    sigmoid: "Can saturate at extremes",
    tanh: "Can saturate at extremes",
    relu: "Negative values become zero",
    leaky_relu: "Leak slope is fixed",
    softsign: "Slower saturation than tanh",
  };
  const rows = {};
  experiment.linear_validation.forEach((row) => {
    if (!rows[row.activation] ||
        row.f1 > rows[row.activation].f1 ||
        (row.f1 === rows[row.activation].f1 &&
         row.accuracy > rows[row.activation].accuracy)) {
      rows[row.activation] = row;
    }
  });
  const ranked = Object.keys(rows).sort((left, right) =>
    rows[right].f1 - rows[left].f1 ||
    rows[right].accuracy - rows[left].accuracy
  );
  drawActivationGraph(ranked, rows, thresholds);
  document.getElementById("activation-table").innerHTML = `
    <table>
      <thead><tr><th>Rank</th><th>Activation</th><th>Threshold</th><th>Best setting</th><th>Validation F1</th><th>Accuracy</th><th>Main strength</th><th>Main limitation</th></tr></thead>
      <tbody>${ranked.map((activation, index) => {
        const row = rows[activation];
        return `<tr class="${index < 3 ? "selected" : ""}">
          <td>${index + 1}</td>
          <td>${titleCase(activation.replaceAll("_", " "))}</td>
          <td>${thresholds[activation]}</td>
          <td>η ${row.learning_rate} · ${row.epochs} epochs</td>
          <td>${Number(row.f1).toFixed(4)}</td>
          <td>${Number(row.accuracy).toFixed(4)}</td>
          <td>${strengths[activation]}</td>
          <td>${limitations[activation]}</td>
        </tr>`;
      }).join("")}</tbody>
    </table>`;
}

function renderWeights() {
  const weights = experiment.analysis.linear_weights.slice(0, 12);
  const maximum = Math.max(...weights.map((item) => Math.abs(item.weight)), 1e-12);
  document.getElementById("weight-chart").innerHTML = weights.map((item, index) => {
    const width = Math.max(1, Math.abs(item.weight) / maximum * 46);
    const positive = item.weight >= 0;
    const position = positive ? 50 : 50 - width;
    return `
      <div class="weight-row" style="animation-delay:${Math.min(index * 25, 250)}ms">
        <span class="weight-name" title="${item.feature}">${item.feature}</span>
        <div class="weight-track" aria-label="${item.feature}, weight ${item.weight.toFixed(4)}">
          <span class="weight-bar ${positive ? "positive" : "negative"}" style="left:${position}%;width:${width}%;transform-origin:${positive ? "left" : "right"}"></span>
        </div>
        <span class="weight-value">${item.weight >= 0 ? "+" : ""}${item.weight.toFixed(3)}</span>
      </div>`;
  }).join("");
}

function drawBoundary() {
  const canvas = document.getElementById("boundary-chart");
  const previous = boundaryStates.get(canvas);
  if (previous) {
    canvas.removeEventListener("pointermove", previous.pointerMove);
    canvas.removeEventListener("pointerleave", previous.pointerLeave);
  }
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const context = canvas.getContext("2d");
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  const padding = { top: 20, right: 16, bottom: 36, left: 48 };
  const plotWidth = width - padding.left - padding.right;
  const plotHeight = height - padding.top - padding.bottom;
  const data = experiment.analysis.decision_boundary;
  const model = document.getElementById("boundary-model").value;
  const grid = model === "knn" ? data.knn_grid : data.linear_grid;
  const minX = data.x[0];
  const maxX = data.x[data.x.length - 1];
  const minY = data.y[0];
  const maxY = data.y[data.y.length - 1];
  const xPosition = (value) => padding.left + (value - minX) / (maxX - minX) * plotWidth;
  const yPosition = (value) => padding.top + (maxY - value) / (maxY - minY) * plotHeight;
  const cellWidth = plotWidth / grid[0].length + 1;
  const cellHeight = plotHeight / grid.length + 1;
  grid.forEach((row, rowIndex) => row.forEach((label, columnIndex) => {
    context.fillStyle = label === 1 ? "#f9e7dc" : "#e8ecff";
    context.fillRect(
      padding.left + columnIndex * plotWidth / grid[0].length,
      padding.top + plotHeight - (rowIndex + 1) * plotHeight / grid.length,
      cellWidth,
      cellHeight,
    );
  }));

  context.strokeStyle = "#b7c0d0";
  context.lineWidth = 1;
  context.font = "9px system-ui";
  context.fillStyle = "#77849a";
  for (let tick = 0; tick <= 4; tick += 1) {
    const valueX = minX + (maxX - minX) * tick / 4;
    const valueY = minY + (maxY - minY) * tick / 4;
    const x = xPosition(valueX);
    const y = yPosition(valueY);
    context.beginPath(); context.moveTo(x, padding.top + plotHeight); context.lineTo(x, padding.top + plotHeight + 4); context.stroke();
    context.textAlign = "center"; context.fillText(valueX.toFixed(1), x, height - 14);
    context.beginPath(); context.moveTo(padding.left - 4, y); context.lineTo(padding.left, y); context.stroke();
    context.textAlign = "right"; context.fillText(valueY.toFixed(1), padding.left - 7, y + 3);
  }
  context.strokeStyle = "#aab4c4";
  context.strokeRect(padding.left, padding.top, plotWidth, plotHeight);
  context.fillStyle = "#68768a";
  context.textAlign = "center";
  context.fillText(data.features[0], padding.left + plotWidth / 2, height - 2);
  context.save();
  context.translate(11, padding.top + plotHeight / 2);
  context.rotate(-Math.PI / 2);
  context.fillText(data.features[1], 0, 0);
  context.restore();

  const points = data.test_points.map((point) => ({
    ...point,
    screenX: xPosition(point.x),
    screenY: yPosition(point.y),
    prediction: model === "knn" ? point.knn_predicted : point.linear_predicted,
  }));
  points.forEach((point) => {
    const color = point.actual === 1 ? "#de7848" : "#5369d4";
    context.beginPath();
    context.fillStyle = color;
    context.strokeStyle = "#fff";
    context.lineWidth = 1.4;
    context.arc(point.screenX, point.screenY, 3.5, 0, Math.PI * 2);
    context.fill();
    context.stroke();
    if (point.prediction !== point.actual) {
      context.strokeStyle = "#26334a";
      context.lineWidth = 1.4;
      context.beginPath();
      context.moveTo(point.screenX - 3, point.screenY - 3);
      context.lineTo(point.screenX + 3, point.screenY + 3);
      context.moveTo(point.screenX + 3, point.screenY - 3);
      context.lineTo(point.screenX - 3, point.screenY + 3);
      context.stroke();
    }
  });
  const baseCanvas = document.createElement("canvas");
  baseCanvas.width = canvas.width;
  baseCanvas.height = canvas.height;
  baseCanvas.getContext("2d").drawImage(canvas, 0, 0);

  const state = { points, draw: null, pointerMove: null, pointerLeave: null };
  state.draw = (hoveredPoint = null) => {
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.drawImage(baseCanvas, 0, 0);
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    if (!hoveredPoint) return;
    const label = hoveredPoint.actual === 1 ? "malignant" : "benign";
    const predicted = hoveredPoint.prediction === 1 ? "malignant" : "benign";
    const text = `Case #${hoveredPoint.sample_id} · actual ${label} · visual model predicts ${predicted}`;
    context.font = "10px system-ui";
    const tooltipWidth = context.measureText(text).width + 18;
    const tooltipX = Math.max(padding.left, Math.min(width - padding.right - tooltipWidth, hoveredPoint.screenX - tooltipWidth / 2));
    const tooltipY = Math.max(2, hoveredPoint.screenY - 28);
    context.fillStyle = "#18243a";
    context.beginPath(); context.roundRect(tooltipX, tooltipY, tooltipWidth, 22, 6); context.fill();
    context.fillStyle = "#fff"; context.textAlign = "center";
    context.fillText(text, tooltipX + tooltipWidth / 2, tooltipY + 14);
  };
  state.pointerMove = (event) => {
    const bounds = canvas.getBoundingClientRect();
    const x = event.clientX - bounds.left;
    const y = event.clientY - bounds.top;
    const hovered = points.find((point) => Math.hypot(point.screenX - x, point.screenY - y) < 9);
    state.draw(hovered);
    canvas.style.cursor = hovered ? "pointer" : "crosshair";
  };
  state.pointerLeave = () => {
    state.draw();
    canvas.style.cursor = "crosshair";
  };
  canvas.addEventListener("pointermove", state.pointerMove);
  canvas.addEventListener("pointerleave", state.pointerLeave);
  boundaryStates.set(canvas, state);
}

function render(data) {
  experiment = data;
  const dataset = data.dataset;
  document.getElementById("analysis-meta").innerHTML = `
    <span class="meta-chip">${dataset.samples} examples</span>
    <span class="meta-chip">${dataset.features} features</span>
    <span class="meta-chip">Positive class · malignant</span>
    <span class="meta-chip">Seed ${dataset.seed}</span>`;
  renderErrors();
  document.getElementById("error-model").addEventListener("change", renderErrors);
  document.getElementById("error-kind").addEventListener("change", renderErrors);

  document.getElementById("knn-metric").addEventListener("change", renderKnnTuning);
  const rates = [...new Set(data.linear_validation.map((row) => row.learning_rate))].sort((a, b) => a - b);
  document.getElementById("learning-rate").innerHTML = rates.map((rate) =>
    `<option value="${rate}">${rate}</option>`
  ).join("");
  document.getElementById("learning-rate").addEventListener("change", renderLinearTuning);
  renderKnnTuning();
  renderLinearTuning();
  renderActivationComparison();
  renderWeights();

  document.getElementById("boundary-model").addEventListener("change", drawBoundary);
  drawBoundary();
  window.addEventListener("resize", () => {
    renderKnnTuning();
    renderLinearTuning();
    renderActivationComparison();
    drawBoundary();
  });
}

fetch("/results/experiment.json")
  .then((response) => {
    if (!response.ok) throw new Error(`Could not load experiment data (${response.status})`);
    return response.json();
  })
  .then(render)
  .catch((error) => {
    document.querySelector("main").insertAdjacentHTML("beforeend",
      `<section class="panel"><strong>Analysis data unavailable.</strong><p>${error.message}. Run the experiment first and reload this page.</p></section>`);
  });
