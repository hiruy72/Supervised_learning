const formatCount = (value) => Number(value).toLocaleString();
const formatValue = (value) => Number(value).toLocaleString(undefined, { maximumFractionDigits: 3 });
const formatSigned = (value) => `${Number(value) >= 0 ? "+" : ""}${Number(value).toFixed(3)}`;

const steps = [
  {
    title: "Load and validate",
    eyebrow: "01 · START WITH THE DATA",
    description: "Load the Breast Cancer Wisconsin data as a feature matrix X and a label vector y. Before splitting, the pipeline checks that features are real, finite, two-dimensional values and that labels are aligned binary values.",
    rule: "No missing values are filled silently: malformed, non-finite, or mismatched input is rejected with an explicit error.",
    caption: "Dataset and data quality",
  },
  {
    title: "Make the positive class explicit",
    eyebrow: "02 · ENCODE THE LABELS",
    description: "The dataset's source class IDs are not the same as our model convention. Map benign to 0 and malignant to 1 so that positive-class precision, recall, F1, and false negatives refer to malignant cases.",
    rule: "Class encoding changes labels only. It does not alter or reorder the feature rows.",
    caption: "Source labels → model labels",
  },
  {
    title: "Split before fitting anything",
    eyebrow: "03 · KEEP EVALUATION FAIR",
    description: "A fixed seed creates an 80% development set and a 20% held-out test set. Stratified five-fold cross-validation then rotates one validation fold while the other four folds train.",
    rule: "Preprocessing and models fit inside each fold. The test set is held back until setting selection is complete.",
    caption: "Development → five folds → held-out test",
  },
  {
    title: "Scale with training statistics",
    eyebrow: "04 · PUT FEATURES ON A FAIR SCALE",
    description: "For each feature and cross-validation fold, learn its mean and population standard deviation from that fold's training rows only. Apply those same values to the validation fold. After selection, fit once on all development rows before the held-out test.",
    rule: "z = (x − fold-training mean) / fold-training standard deviation. A constant training feature uses scale 1.",
    caption: "Explore a real training example",
  },
];

let experiment;
let activeStep = 0;

function renderExplanation(index) {
  const step = steps[index];
  const target = document.getElementById("step-explainer");
  target.classList.remove("stage-enter");
  void target.offsetWidth;
  target.classList.add("stage-enter");
  target.innerHTML = `
    <p class="step-kicker">${step.eyebrow}</p>
    <h3>${step.title}</h3>
    <p>${step.description}</p>
    <div class="step-rule">${step.rule}</div>`;
}

function renderLoadVisual(preprocessing) {
  const [rows, columns] = preprocessing.feature_matrix_shape;
  const total = preprocessing.rows;
  const benignPercent = preprocessing.class_counts.benign / total * 100;
  const malignantPercent = preprocessing.class_counts.malignant / total * 100;
  const cells = Array.from({ length: 32 }, (_, index) => {
    const opacity = (0.25 + ((index * 17) % 70) / 100).toFixed(2);
    return `<span style="--cell-opacity:${opacity}"></span>`;
  }).join("");
  return `
    <div class="visual-heading"><strong>Input snapshot</strong><span>FEATURES · X</span></div>
    <div class="data-facts">
      <div class="data-fact"><strong>${formatCount(rows)}</strong><span>examples / rows</span></div>
      <div class="data-fact"><strong>${columns}</strong><span>numeric features</span></div>
      <div class="data-fact"><strong>${total}</strong><span>binary labels / y</span></div>
    </div>
    <div class="matrix-wrap">
      <div class="feature-matrix" aria-label="Illustration of a feature matrix">${cells}</div>
      <div class="matrix-caption">Matrix illustration.<br>Each row is one case.</div>
    </div>
    <div class="class-balance">
      <div class="visual-heading"><strong>Original class balance</strong><span>${formatCount(total)} total</span></div>
      <div class="balance-row benign"><span>Benign</span><div class="balance-track"><span style="width:${benignPercent}%"></span></div><strong>${formatCount(preprocessing.class_counts.benign)}</strong></div>
      <div class="balance-row malignant"><span>Malignant</span><div class="balance-track"><span style="width:${malignantPercent}%"></span></div><strong>${formatCount(preprocessing.class_counts.malignant)}</strong></div>
    </div>`;
}

function renderEncodingVisual(preprocessing) {
  const rows = preprocessing.class_mapping.map((mapping) => `
    <div class="mapping-row">
      <div class="mapping-value">
        <span>Source label</span><strong>${mapping.source_label}</strong>
      </div>
      <div class="mapping-arrow" aria-hidden="true">→</div>
      <div class="mapping-value encoded">
        <span>Model label</span><strong>${mapping.encoded_label}</strong>
      </div>
      <span class="class-pill ${mapping.class_name}">${mapping.class_name}</span>
    </div>`).join("");
  return `
    <div class="visual-heading"><strong>Label remapping</strong><span>LABELS · y</span></div>
    <div class="mapping-list">${rows}</div>
    <p class="mapping-note">Source IDs are taken from the dataset metadata; the final encoding is always benign = 0 and malignant = 1. Counts are unchanged by encoding.</p>`;
}

function renderSplitVisual(preprocessing, dataset) {
  const total = preprocessing.rows;
  const segments = preprocessing.split_counts.map((split, index) => {
    const type = ["train", "test"][index];
    const percent = split.samples / total * 100;
    return `<div class="split-segment ${type}" style="width:${percent}%">
      <strong>${split.name}</strong><span>${split.samples} · ${percent.toFixed(0)}%</span>
    </div>`;
  }).join("");
  const cards = preprocessing.split_counts.map((split) => {
    const benignWidth = split.benign / split.samples * 100;
    const malignantWidth = split.malignant / split.samples * 100;
    return `<article class="split-card">
      <header>${split.name}<span>${split.samples} rows</span></header>
      <div class="class-track"><span style="width:${benignWidth}%"></span></div>
      <div class="class-counts"><span>Benign ${split.benign}</span><span>${benignWidth.toFixed(0)}%</span></div>
      <div class="class-track malignant"><span style="width:${malignantWidth}%"></span></div>
      <div class="class-counts"><span>Malignant ${split.malignant}</span><span>${malignantWidth.toFixed(0)}%</span></div>
    </article>`;
  }).join("");
  return `
    <div class="visual-heading"><strong>Stratified partition</strong><span>SEED · ${dataset.seed}</span></div>
    <div class="split-bar" role="img" aria-label="Training, validation, and test split proportions">${segments}</div>
    <div class="split-caption"><span>All ${total} examples</span><strong>Stratification keeps class ratios similar</strong></div>
    <div class="split-cards">${cards}</div>
    <p class="mapping-note">Each row belongs to exactly one partition. The test partition remains untouched during setting selection.</p>`;
}

function renderScaleVisual(preprocessing) {
  const features = preprocessing.scaling.features;
  const options = features.map((feature, index) =>
    `<option value="${index}">${feature.feature.replaceAll("_", " ")}</option>`
  ).join("");
  return `
    <div class="visual-heading"><strong>Try the standardization formula</strong><span>FIT ON · TRAINING ONLY</span></div>
    <label class="feature-picker" for="feature-select">Choose one feature
      <select id="feature-select">${options}</select>
    </label>
    <div id="scale-detail"></div>`;
}

function updateScaleDetail(features, index) {
  const feature = features[index];
  const position = Math.max(2, Math.min(98, (feature.standardized_value + 3) / 6 * 100));
  document.getElementById("scale-detail").innerHTML = `
    <div class="feature-measures">
      <div class="measure"><span>Observed training value · x</span><strong>${formatValue(feature.raw_value)}</strong></div>
      <div class="measure"><span>Training mean · μ</span><strong>${formatValue(feature.training_mean)}</strong></div>
      <div class="measure"><span>Training std · σ</span><strong>${formatValue(feature.training_std)}</strong></div>
    </div>
    <div class="equation" aria-label="Observed value minus training mean, divided by training standard deviation">
      <div class="equation-piece"><span>x</span><strong>${formatValue(feature.raw_value)}</strong></div>
      <span class="equation-symbol">−</span>
      <div class="equation-piece"><span>μ train</span><strong>${formatValue(feature.training_mean)}</strong></div>
      <span class="equation-symbol">÷</span>
      <div class="equation-piece"><span>σ train</span><strong>${formatValue(feature.training_std)}</strong></div>
      <span class="equation-symbol">=</span>
      <div class="equation-piece equation-result"><span>z score</span><strong>${formatSigned(feature.standardized_value)}</strong></div>
    </div>
    <div class="scale-gauge-title"><span>Standardized value · ${feature.feature.replaceAll("_", " ")}</span><span>training scale</span></div>
    <div class="scale-gauge"><span class="scale-marker" style="left:${position}%"></span></div>
    <div class="gauge-labels"><span>−3σ</span><span>−2σ</span><span>−1σ</span><span>0</span><span>+1σ</span><span>+2σ</span><span>+3σ</span></div>
    <p class="scale-caption">Training values are centered around 0 with standard deviation around 1. This row's transformed value is <strong>${formatSigned(feature.standardized_value)}</strong>. Values outside this range are allowed; the gauge marker is clipped for display.</p>`;
}

function renderVisual(index) {
  const preprocessing = experiment.preprocessing;
  const visual = document.getElementById("step-visual");
  visual.classList.remove("stage-enter");
  void visual.offsetWidth;
  visual.classList.add("stage-enter");
  if (index === 0) {
    visual.innerHTML = renderLoadVisual(preprocessing);
  } else if (index === 1) {
    visual.innerHTML = renderEncodingVisual(preprocessing);
  } else if (index === 2) {
    visual.innerHTML = renderSplitVisual(preprocessing, experiment.dataset);
  } else {
    visual.innerHTML = renderScaleVisual(preprocessing);
    const select = document.getElementById("feature-select");
    updateScaleDetail(preprocessing.scaling.features, Number(select.value));
    select.addEventListener("change", (event) =>
      updateScaleDetail(preprocessing.scaling.features, Number(event.target.value))
    );
  }
}

function showStep(index) {
  activeStep = Math.max(0, Math.min(steps.length - 1, index));
  document.querySelectorAll(".step-tab").forEach((tab, tabIndex) => {
    if (tabIndex === activeStep) {
      tab.setAttribute("aria-current", "step");
      tab.classList.remove("is-complete");
    } else {
      tab.removeAttribute("aria-current");
      tab.classList.toggle("is-complete", tabIndex < activeStep);
    }
  });
  document.getElementById("step-count").textContent = `STEP ${String(activeStep + 1).padStart(2, "0")} / 04`;
  document.getElementById("step-progress").style.transform = `scaleX(${activeStep / (steps.length - 1)})`;
  document.getElementById("control-caption").textContent = steps[activeStep].caption;
  document.getElementById("previous-step").disabled = activeStep === 0;
  const nextButton = document.getElementById("next-step");
  nextButton.textContent = activeStep === steps.length - 1 ? "Back to start ↺" : "Next step →";
  renderExplanation(activeStep);
  renderVisual(activeStep);
}

function initialize(experimentData) {
  experiment = experimentData;
  const preprocessing = experiment.preprocessing;
  document.getElementById("prep-meta").innerHTML = `
    <span class="meta-chip">${formatCount(preprocessing.rows)} examples</span>
    <span class="meta-chip">${preprocessing.features} features</span>
    <span class="meta-chip">Positive class · malignant</span>
    <span class="meta-chip">Seed ${experiment.dataset.seed}</span>`;
  document.querySelectorAll(".step-tab").forEach((tab) =>
    tab.addEventListener("click", () => showStep(Number(tab.dataset.step)))
  );
  document.getElementById("previous-step").addEventListener("click", () => showStep(activeStep - 1));
  document.getElementById("next-step").addEventListener("click", () =>
    showStep(activeStep === steps.length - 1 ? 0 : activeStep + 1)
  );
  showStep(0);
}

fetch("/results/experiment.json")
  .then((response) => {
    if (!response.ok) throw new Error(`Could not load experiment data (${response.status})`);
    return response.json();
  })
  .then(initialize)
  .catch((error) => {
    document.getElementById("step-panel").innerHTML =
      `<div class="load-error">Preprocessing data is unavailable: ${error.message}. Run the experiment first, then reload this page.</div>`;
  });
