/**
 * app.js
 * Main application controller for the ML Predictive Modeling Playground.
 * Handles UI state, event listeners, training orchestration, and visualizations.
 */

'use strict';

// ==========================================
// APP STATE
// ==========================================
const AppState = {
  dataset: 'iris',
  algo: 'lr',
  testRatio: 0.20,
  seed: 42,
  hyperparams: {},
  result: null,
};

// ==========================================
// HYPERPARAMETER CONFIGS
// ==========================================
const HyperparamConfigs = {
  lr: [
    { id: 'lr', label: 'Learning Rate', type: 'range', min: 0.001, max: 0.5, step: 0.001, default: 0.1, format: v => v.toFixed(3) },
    { id: 'maxIter', label: 'Max Iterations', type: 'range', min: 100, max: 2000, step: 100, default: 500, format: v => v },
    { id: 'C', label: 'Regularization (C)', type: 'range', min: 0.1, max: 10, step: 0.1, default: 1.0, format: v => v.toFixed(1) },
  ],
  dt: [
    { id: 'maxDepth', label: 'Max Depth', type: 'range', min: 1, max: 15, step: 1, default: 5, format: v => v },
    { id: 'minSamplesSplit', label: 'Min Samples Split', type: 'range', min: 2, max: 20, step: 1, default: 2, format: v => v },
    { id: 'criterion', label: 'Criterion', type: 'select', options: ['gini', 'entropy'], default: 'gini' },
  ],
  rf: [
    { id: 'nEstimators', label: 'Number of Trees', type: 'range', min: 5, max: 50, step: 5, default: 20, format: v => v },
    { id: 'maxDepth', label: 'Max Depth', type: 'range', min: 2, max: 12, step: 1, default: 6, format: v => v },
    { id: 'minSamplesSplit', label: 'Min Samples Split', type: 'range', min: 2, max: 20, step: 1, default: 2, format: v => v },
  ],
};

// ==========================================
// DOM HELPERS
// ==========================================
const $ = id => document.getElementById(id);
const create = tag => document.createElement(tag);

function fmt(v, digits = 4) {
  return (v * 100).toFixed(digits - 2) + '%';
}

function fmtNum(v, d = 3) {
  return v.toFixed(d);
}

// Color scale for confusion matrix cells
function cmColor(value, max) {
  const ratio = max > 0 ? value / max : 0;
  if (ratio < 0.3) return `rgba(99,102,241,${0.1 + ratio * 0.5})`;
  if (ratio < 0.6) return `rgba(99,102,241,${0.3 + ratio * 0.5})`;
  return `rgba(99,102,241,${0.5 + ratio * 0.45})`;
}

// ==========================================
// INITIALIZE
// ==========================================
document.addEventListener('DOMContentLoaded', () => {
  initDatasetCards();
  initAlgoCards();
  initHyperparams();
  initSliders();
  initTrainButton();
  initRetryButton();
});

// ==========================================
// DATASET CARDS
// ==========================================
function initDatasetCards() {
  document.querySelectorAll('.dataset-card').forEach(card => {
    card.addEventListener('click', () => {
      document.querySelectorAll('.dataset-card').forEach(c => c.classList.remove('active'));
      card.classList.add('active');
      AppState.dataset = card.dataset.dataset;
    });
  });
}

// ==========================================
// ALGO CARDS
// ==========================================
function initAlgoCards() {
  document.querySelectorAll('.algo-card').forEach(card => {
    card.addEventListener('click', () => {
      document.querySelectorAll('.algo-card').forEach(c => c.classList.remove('active'));
      card.classList.add('active');
      AppState.algo = card.dataset.algo;
      renderHyperparams(AppState.algo);
    });
  });
}

// ==========================================
// HYPERPARAMETERS
// ==========================================
function renderHyperparams(algo) {
  const configs = HyperparamConfigs[algo];
  const grid = $('paramsGrid');
  grid.innerHTML = '';
  AppState.hyperparams = {};

  configs.forEach(cfg => {
    AppState.hyperparams[cfg.id] = cfg.default;
    const item = create('div');
    item.className = 'param-item';

    if (cfg.type === 'range') {
      item.innerHTML = `
        <label for="param-${cfg.id}">${cfg.label}</label>
        <input type="range" id="param-${cfg.id}" 
          min="${cfg.min}" max="${cfg.max}" step="${cfg.step}" value="${cfg.default}" />
        <span class="param-val" id="pval-${cfg.id}">${cfg.format(cfg.default)}</span>
      `;
      grid.appendChild(item);
      const input = item.querySelector(`#param-${cfg.id}`);
      const valSpan = item.querySelector(`#pval-${cfg.id}`);
      input.addEventListener('input', () => {
        const v = +input.value;
        AppState.hyperparams[cfg.id] = v;
        valSpan.textContent = cfg.format(v);
      });
    } else if (cfg.type === 'select') {
      item.innerHTML = `
        <label for="param-${cfg.id}">${cfg.label}</label>
        <select id="param-${cfg.id}">
          ${cfg.options.map(o => `<option value="${o}" ${o === cfg.default ? 'selected' : ''}>${o}</option>`).join('')}
        </select>
      `;
      grid.appendChild(item);
      const sel = item.querySelector(`#param-${cfg.id}`);
      sel.addEventListener('change', () => { AppState.hyperparams[cfg.id] = sel.value; });
    }
  });
}

function initHyperparams() {
  renderHyperparams(AppState.algo);
}

// ==========================================
// SLIDERS
// ==========================================
function initSliders() {
  const splitSlider = $('splitSlider');
  const seedInput = $('seedInput');

  splitSlider.addEventListener('input', () => {
    const val = +splitSlider.value;
    AppState.testRatio = (100 - val) / 100;
    $('splitValue').textContent = `${val}% / ${100 - val}%`;
    $('splitBarTrain').style.width = val + '%';
    $('splitBarTrain').querySelector('span').textContent = `Train (${val}%)`;
    $('splitBarTest').style.width = (100 - val) + '%';
    $('splitBarTest').querySelector('span').textContent = `Test (${100 - val}%)`;
  });

  seedInput.addEventListener('input', () => {
    AppState.seed = +seedInput.value;
    $('seedDisplay').textContent = AppState.seed;
  });
}

// ==========================================
// TRAIN BUTTON
// ==========================================
function initTrainButton() {
  $('trainBtn').addEventListener('click', startTraining);
}

function initRetryButton() {
  $('retryBtn').addEventListener('click', () => {
    $('resultsSection').style.display = 'none';
    $('trainBtn').disabled = false;
    $('trainBtnText').textContent = 'Train Model';
    window.scrollTo({ top: 0, behavior: 'smooth' });
  });
}

// ==========================================
// TRAINING ORCHESTRATION
// ==========================================
function startTraining() {
  $('trainBtn').disabled = true;
  $('trainBtnText').textContent = 'Training...';

  const resultsSection = $('resultsSection');
  resultsSection.style.display = 'block';

  const trainingProgress = $('trainingProgress');
  const resultsDashboard = $('resultsDashboard');
  trainingProgress.style.display = 'block';
  resultsDashboard.style.display = 'none';

  const progressBar = $('progressBar');
  const progressSteps = $('progressSteps');
  progressSteps.innerHTML = '';

  resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

  const steps = [
    { msg: 'Loading dataset...', pct: 10, delay: 200 },
    { msg: 'Normalizing features...', pct: 20, delay: 400 },
    { msg: 'Splitting train/test sets...', pct: 30, delay: 600 },
    { msg: `Initializing ${getAlgoName(AppState.algo)} model...`, pct: 45, delay: 900 },
    { msg: 'Training model on training data...', pct: 65, delay: 1300 },
    { msg: 'Evaluating on test set...', pct: 80, delay: 1700 },
    { msg: 'Computing metrics & visualizations...', pct: 92, delay: 2000 },
    { msg: 'Training complete! ✓', pct: 100, delay: 2300 },
  ];

  function addStep(msg, done = false) {
    const div = create('div');
    div.className = 'progress-step';
    div.innerHTML = `<span class="${done ? 'step-check' : 'step-loading'}">${done ? '✓' : '›'}</span> ${msg}`;
    progressSteps.appendChild(div);
    progressSteps.scrollTop = progressSteps.scrollHeight;
  }

  let i = 0;
  function runStep() {
    if (i >= steps.length) return;
    const step = steps[i++];
    setTimeout(() => {
      progressBar.style.width = step.pct + '%';
      addStep(step.msg, step.pct === 100);
      if (i < steps.length) runStep();
      else {
        // Actual training
        setTimeout(() => {
          try {
            const result = trainModel({
              datasetName: AppState.dataset,
              algoName: AppState.algo,
              hyperparams: AppState.hyperparams,
              testRatio: AppState.testRatio,
              seed: AppState.seed,
            });
            AppState.result = result;
            trainingProgress.style.display = 'none';
            resultsDashboard.style.display = 'block';
            renderResults(result);
            $('trainBtnText').textContent = 'Retrain Model';
            $('trainBtn').disabled = false;
          } catch (err) {
            console.error(err);
            addStep(`Error: ${err.message}`, false);
          }
        }, 500);
      }
    }, step.delay - (i > 1 ? steps[i - 2].delay : 0));
  }
  runStep();
}

function getAlgoName(algo) {
  return { lr: 'Regression', dt: 'Decision Tree', rf: 'Random Forest' }[algo];
}

// ==========================================
// RENDER RESULTS
// ==========================================
function renderResults(result) {
  renderMetrics(result);
  if (result.task === 'classification') {
    renderConfusionMatrix(result);
    renderROCCurve(result);
    $('confusionCard').style.display = '';
    $('rocCard').style.display = '';
    $('reportCard').style.display = '';
    renderClassificationReport(result);
    if (result.treeStructure) {
      $('treeCard').style.display = '';
      renderTreeVisualization(result.treeStructure, result);
    } else {
      $('treeCard').style.display = 'none';
    }
  } else {
    $('confusionCard').style.display = 'none';
    $('rocCard').style.display = 'none';
    $('reportCard').style.display = 'none';
    $('treeCard').style.display = 'none';
  }
  renderFeatureImportance(result);
  renderScatter(result);
  renderLearningCurve(result);

  // Animate in
  $('resultsDashboard').style.opacity = '0';
  $('resultsDashboard').style.transform = 'translateY(20px)';
  $('resultsDashboard').style.transition = 'opacity 0.5s ease, transform 0.5s ease';
  setTimeout(() => {
    $('resultsDashboard').style.opacity = '1';
    $('resultsDashboard').style.transform = 'translateY(0)';
  }, 50);
}

// ==========================================
// METRICS CARDS
// ==========================================
function renderMetrics(result) {
  const grid = $('metricsGrid');
  grid.innerHTML = '';
  const metrics = [];

  if (result.task === 'classification') {
    metrics.push({ cls: 'accuracy', icon: '🎯', name: 'Accuracy', value: fmt(result.accuracy), sub: `${Math.round(result.accuracy * result.testSize)} / ${result.testSize} correct` });
    metrics.push({ cls: 'precision', icon: '🔍', name: 'Precision', value: fmt(result.macro.precision), sub: 'Macro averaged' });
    metrics.push({ cls: 'recall', icon: '📡', name: 'Recall', value: fmt(result.macro.recall), sub: 'Macro averaged' });
    metrics.push({ cls: 'f1', icon: '⚖️', name: 'F1 Score', value: fmt(result.macro.f1), sub: 'Harmonic mean' });
    metrics.push({ cls: 'auc', icon: '📈', name: 'ROC AUC', value: fmtNum(result.roc.auc), sub: 'Area under curve' });
  } else {
    metrics.push({ cls: 'accuracy', icon: '📏', name: 'R² Score', value: fmtNum(Math.max(0, result.r2)), sub: 'Coefficient of determination' });
    metrics.push({ cls: 'mse', icon: '📉', name: 'MSE', value: fmtNum(result.mse), sub: 'Mean squared error' });
    metrics.push({ cls: 'recall', icon: '⚡', name: 'RMSE', value: fmtNum(result.rmse), sub: 'Root mean squared error' });
    metrics.push({ cls: 'f1', icon: '🎯', name: 'MAE', value: fmtNum(result.mae), sub: 'Mean absolute error' });
  }

  metrics.forEach((m, idx) => {
    const card = create('div');
    card.className = `metric-card ${m.cls}`;
    card.style.animationDelay = `${idx * 0.1}s`;
    card.innerHTML = `
      <div class="metric-icon">${m.icon}</div>
      <div class="metric-name">${m.name}</div>
      <div class="metric-value count-up">${m.value}</div>
      <div class="metric-sub">${m.sub}</div>
    `;
    grid.appendChild(card);
  });
}

// ==========================================
// CONFUSION MATRIX
// ==========================================
function renderConfusionMatrix(result) {
  const { cm, classNames } = result;
  const K = cm.length;
  const maxVal = Math.max(...cm.flat());
  const container = $('confusionMatrix');
  container.innerHTML = '';

  const wrapper = create('div');
  wrapper.className = 'cm-wrapper';

  // Header row with "Predicted" labels
  const headerRow = create('div');
  headerRow.className = 'cm-row';
  const empty = create('div');
  empty.className = 'cm-label';
  empty.style.cssText = 'writing-mode:horizontal-tb;font-size:11px;color:var(--text-muted);';
  empty.textContent = '↓ Actual / Predicted →';
  headerRow.appendChild(empty);

  classNames.forEach(cn => {
    const lbl = create('div');
    lbl.className = 'cm-col-label';
    lbl.textContent = cn.length > 8 ? cn.slice(0, 8) + '…' : cn;
    headerRow.appendChild(lbl);
  });
  wrapper.appendChild(headerRow);

  cm.forEach((row, i) => {
    const rowEl = create('div');
    rowEl.className = 'cm-row';

    const lbl = create('div');
    lbl.className = 'cm-label';
    lbl.textContent = classNames[i].length > 8 ? classNames[i].slice(0, 8) + '…' : classNames[i];
    rowEl.appendChild(lbl);

    row.forEach((val, j) => {
      const cell = create('div');
      cell.className = 'cm-cell';
      const isDiag = i === j;
      cell.style.background = isDiag
        ? `rgba(16,185,129,${0.15 + (val / maxVal) * 0.65})`
        : `rgba(244,63,94,${val > 0 ? 0.1 + (val / maxVal) * 0.5 : 0.05})`;
      cell.style.color = isDiag ? '#34d399' : (val > 0 ? '#fb7185' : 'var(--text-muted)');
      cell.style.border = `1px solid ${isDiag ? 'rgba(16,185,129,0.3)' : (val > 0 ? 'rgba(244,63,94,0.2)' : 'rgba(255,255,255,0.05)')}`;
      cell.innerHTML = `
        ${val}
        <span class="cm-cell-sub">${maxVal > 0 ? (val / maxVal * 100).toFixed(0) : 0}%</span>
      `;
      cell.title = `Actual: ${classNames[i]}, Predicted: ${classNames[j]}, Count: ${val}`;
      rowEl.appendChild(cell);
    });

    wrapper.appendChild(rowEl);
  });

  container.appendChild(wrapper);
}

// ==========================================
// ROC CURVE
// ==========================================
function renderROCCurve(result) {
  const canvas = $('rocCanvas');
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const pad = { top: 20, right: 20, bottom: 50, left: 55 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  // Background
  ctx.fillStyle = 'rgba(17,24,39,0.8)';
  ctx.roundRect(0, 0, W, H, 12);
  ctx.fill();

  // Grid
  ctx.strokeStyle = 'rgba(255,255,255,0.06)';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const x = pad.left + (i / 4) * pw;
    const y = pad.top + (i / 4) * ph;
    ctx.beginPath(); ctx.moveTo(x, pad.top); ctx.lineTo(x, pad.top + ph); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(pad.left + pw, y); ctx.stroke();
  }

  // Diagonal (random classifier)
  ctx.setLineDash([6, 4]);
  ctx.strokeStyle = 'rgba(255,255,255,0.2)';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top + ph);
  ctx.lineTo(pad.left + pw, pad.top);
  ctx.stroke();
  ctx.setLineDash([]);

  // Axis labels
  ctx.fillStyle = 'rgba(148,163,184,0.9)';
  ctx.font = '12px Inter, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('False Positive Rate', pad.left + pw / 2, H - 8);

  ctx.save();
  ctx.translate(14, pad.top + ph / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = 'center';
  ctx.fillText('True Positive Rate', 0, 0);
  ctx.restore();

  // Tick labels
  ctx.textAlign = 'right';
  ctx.font = '11px Inter, sans-serif';
  for (let i = 0; i <= 4; i++) {
    const v = i / 4;
    const y = pad.top + ph - v * ph;
    ctx.fillText(v.toFixed(1), pad.left - 6, y + 4);
  }
  ctx.textAlign = 'center';
  for (let i = 0; i <= 4; i++) {
    const v = i / 4;
    const x = pad.left + v * pw;
    ctx.fillText(v.toFixed(1), x, pad.top + ph + 16);
  }

  // ROC Curve
  const { fpr, tpr, auc } = result.roc;
  const gradient = ctx.createLinearGradient(pad.left, pad.top, pad.left + pw, pad.top);
  gradient.addColorStop(0, '#6366f1');
  gradient.addColorStop(1, '#a855f7');

  ctx.strokeStyle = gradient;
  ctx.lineWidth = 2.5;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  fpr.forEach((f, i) => {
    const x = pad.left + f * pw;
    const y = pad.top + ph - tpr[i] * ph;
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Fill under curve
  ctx.save();
  ctx.beginPath();
  fpr.forEach((f, i) => {
    const x = pad.left + f * pw;
    const y = pad.top + ph - tpr[i] * ph;
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  });
  ctx.lineTo(pad.left + pw, pad.top + ph);
  ctx.lineTo(pad.left, pad.top + ph);
  ctx.closePath();
  const fillGrad = ctx.createLinearGradient(0, pad.top, 0, pad.top + ph);
  fillGrad.addColorStop(0, 'rgba(99,102,241,0.25)');
  fillGrad.addColorStop(1, 'rgba(99,102,241,0.02)');
  ctx.fillStyle = fillGrad;
  ctx.fill();
  ctx.restore();

  // AUC Label
  ctx.fillStyle = '#818cf8';
  ctx.font = 'bold 14px Inter, sans-serif';
  ctx.textAlign = 'left';
  ctx.fillText(`AUC = ${auc.toFixed(4)}`, pad.left + 12, pad.top + 24);
}

// ==========================================
// FEATURE IMPORTANCE
// ==========================================
function renderFeatureImportance(result) {
  const { featureNames, featureImportance } = result;
  const container = $('featureBars');
  container.innerHTML = '';

  if (!featureImportance) {
    container.innerHTML = '<p style="color:var(--text-muted)">Not available for this model.</p>';
    return;
  }

  // Sort by importance
  const pairs = featureNames.map((name, i) => ({ name, imp: featureImportance[i] ?? 0 }));
  pairs.sort((a, b) => b.imp - a.imp);

  const colors = [
    'linear-gradient(90deg, #6366f1, #818cf8)',
    'linear-gradient(90deg, #a855f7, #c084fc)',
    'linear-gradient(90deg, #06b6d4, #38bdf8)',
    'linear-gradient(90deg, #10b981, #34d399)',
    'linear-gradient(90deg, #f59e0b, #fbbf24)',
    'linear-gradient(90deg, #f43f5e, #fb7185)',
  ];

  pairs.slice(0, 10).forEach((p, idx) => {
    const pct = (p.imp * 100).toFixed(1);
    const row = create('div');
    row.className = 'feature-row';
    row.innerHTML = `
      <div class="feature-name" title="${p.name}">${p.name}</div>
      <div class="feature-bar-track">
        <div class="feature-bar-fill" style="width:0%;background:${colors[idx % colors.length]}" 
          data-target="${p.imp * 100}%"></div>
      </div>
      <div class="feature-pct">${pct}%</div>
    `;
    container.appendChild(row);
  });

  // Animate bars
  setTimeout(() => {
    container.querySelectorAll('.feature-bar-fill').forEach(bar => {
      bar.style.width = bar.dataset.target;
    });
  }, 100);
}

// ==========================================
// SCATTER PLOT
// ==========================================
function renderScatter(result) {
  const canvas = $('scatterCanvas');
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const pad = { top: 20, right: 20, bottom: 50, left: 55 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  ctx.fillStyle = 'rgba(17,24,39,0.8)';
  ctx.roundRect(0, 0, W, H, 12);
  ctx.fill();

  // Grid
  ctx.strokeStyle = 'rgba(255,255,255,0.06)';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const x = pad.left + (i / 4) * pw;
    const y = pad.top + (i / 4) * ph;
    ctx.beginPath(); ctx.moveTo(x, pad.top); ctx.lineTo(x, pad.top + ph); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(pad.left + pw, y); ctx.stroke();
  }

  if (result.task === 'classification') {
    $('scatterTitle').textContent = '🔵 Prediction Distribution';
    $('scatterDesc').textContent = 'Class distribution in test set';

    // Class distribution bar chart
    const { classNames, classes, yTest, yPred } = result;
    const K = classNames.length;
    const barW = (pw / K) * 0.65;
    const gap = (pw / K) * 0.35;

    const colors = ['#6366f1', '#10b981', '#f59e0b', '#f43f5e', '#06b6d4', '#a855f7'];

    const maxCount = Math.max(...classes.map(cls => yTest.filter(v => v === cls).length));

    classes.forEach((cls, i) => {
      const actual = yTest.filter(v => v === cls).length;
      const correct = yTest.filter((v, idx) => v === cls && yPred[idx] === cls).length;
      const x = pad.left + i * (pw / K) + gap / 2;

      // Actual bar
      const bH = (actual / maxCount) * ph;
      ctx.fillStyle = colors[i % colors.length] + '44';
      ctx.beginPath();
      ctx.roundRect(x, pad.top + ph - bH, barW * 0.45, bH, [4, 4, 0, 0]);
      ctx.fill();
      ctx.fillStyle = colors[i % colors.length];
      ctx.strokeStyle = colors[i % colors.length];
      ctx.lineWidth = 1;
      ctx.stroke();

      // Correct bar
      const cH = (correct / maxCount) * ph;
      ctx.fillStyle = colors[i % colors.length];
      ctx.beginPath();
      ctx.roundRect(x + barW * 0.5, pad.top + ph - cH, barW * 0.45, cH, [4, 4, 0, 0]);
      ctx.fill();

      // Labels
      ctx.fillStyle = 'rgba(148,163,184,0.9)';
      ctx.font = '11px Inter, sans-serif';
      ctx.textAlign = 'center';
      const cx = x + barW / 2;
      ctx.fillText(classNames[i].slice(0, 10), cx, pad.top + ph + 16);
      ctx.fillText(actual, x + barW * 0.225, pad.top + ph - bH - 4);
      ctx.fillStyle = colors[i % colors.length];
      ctx.fillText(correct + '✓', x + barW * 0.725, pad.top + ph - cH - 4);
    });

    // Legend
    ctx.fillStyle = 'rgba(148,163,184,0.7)';
    ctx.font = '11px Inter, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillStyle = 'rgba(100,116,139,0.6)';
    ctx.fillRect(pad.left + pw - 110, pad.top + 8, 12, 12);
    ctx.fillStyle = '#6366f1';
    ctx.fillRect(pad.left + pw - 60, pad.top + 8, 12, 12);
    ctx.fillStyle = 'rgba(148,163,184,0.9)';
    ctx.fillText('Total', pad.left + pw - 95, pad.top + 18);
    ctx.fillText('Correct', pad.left + pw - 45, pad.top + 18);

  } else {
    $('scatterTitle').textContent = '🔵 Actual vs Predicted';
    $('scatterDesc').textContent = 'Model predictions on test set';

    const { yTest, yPred } = result;
    const allVals = [...yTest, ...yPred];
    const minV = Math.min(...allVals);
    const maxV = Math.max(...allVals);
    const range = maxV - minV || 1;

    const toX = v => pad.left + ((v - minV) / range) * pw;
    const toY = v => pad.top + ph - ((v - minV) / range) * ph;

    // Perfect line
    ctx.strokeStyle = 'rgba(255,255,255,0.15)';
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top + ph);
    ctx.lineTo(pad.left + pw, pad.top);
    ctx.stroke();
    ctx.setLineDash([]);

    // Scatter points
    yTest.forEach((actual, i) => {
      const pred = yPred[i];
      const x = toX(actual), y = toY(pred);
      const err = Math.abs(actual - pred) / range;
      ctx.globalAlpha = 0.75;
      ctx.fillStyle = `hsl(${240 + err * 60}, 80%, 65%)`;
      ctx.beginPath();
      ctx.arc(x, y, 4, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.globalAlpha = 1;

    // Axis labels
    ctx.fillStyle = 'rgba(148,163,184,0.9)';
    ctx.font = '12px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Actual Value', pad.left + pw / 2, H - 8);
    ctx.save();
    ctx.translate(14, pad.top + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('Predicted Value', 0, 0);
    ctx.restore();

    // Tick labels
    ctx.textAlign = 'right';
    ctx.font = '10px Inter, sans-serif';
    for (let i = 0; i <= 4; i++) {
      const v = minV + (i / 4) * range;
      ctx.fillText(v.toFixed(1), pad.left - 4, pad.top + ph - (i / 4) * ph + 4);
    }
  }
}

// ==========================================
// CLASSIFICATION REPORT
// ==========================================
function renderClassificationReport(result) {
  const { report, classNames, macro } = result;
  const table = $('reportTable');
  table.innerHTML = `
    <thead>
      <tr>
        <th>Class</th>
        <th>Precision</th>
        <th>Recall</th>
        <th>F1 Score</th>
        <th>Support</th>
      </tr>
    </thead>
    <tbody id="reportBody"></tbody>
  `;

  const tbody = table.querySelector('#reportBody');
  report.forEach((r, i) => {
    const tr = create('tr');
    tr.innerHTML = `
      <td>${classNames[i]}</td>
      <td>${(r.precision * 100).toFixed(1)}%</td>
      <td>${(r.recall * 100).toFixed(1)}%</td>
      <td class="f1-col">${(r.f1 * 100).toFixed(1)}%</td>
      <td class="support-col">${r.support}</td>
    `;
    tbody.appendChild(tr);
  });

  // Macro average
  const avgRow = create('tr');
  avgRow.style.borderTop = '2px solid rgba(99,102,241,0.3)';
  avgRow.innerHTML = `
    <td style="color:var(--primary-light);font-weight:700">Macro Avg</td>
    <td>${(macro.precision * 100).toFixed(1)}%</td>
    <td>${(macro.recall * 100).toFixed(1)}%</td>
    <td class="f1-col">${(macro.f1 * 100).toFixed(1)}%</td>
    <td class="support-col">${result.yTest.length}</td>
  `;
  tbody.appendChild(avgRow);
}

// ==========================================
// DECISION TREE VISUALIZATION
// ==========================================
function renderTreeVisualization(node, result) {
  const container = $('treeVisualization');
  container.innerHTML = '';

  function buildHTML(node, depth = 0) {
    if (!node) return '';
    const indent = depth * 28;

    if (node.type === 'leaf') {
      const cls = result.classNames ? result.classNames[node.value] : `Value: ${typeof node.value === 'number' ? node.value.toFixed(2) : node.value}`;
      return `<div style="margin-left:${indent}px;margin:4px 0 4px ${indent}px;">
        <span class="tree-node leaf">🍃 Predict: ${cls} (n=${node.n})</span>
      </div>`;
    }

    const featName = result.featureNames[node.feat] || `Feature ${node.feat}`;
    return `
      <div style="margin:4px 0 4px ${indent}px;">
        <span class="tree-node">📊 ${featName} ≤ ${node.thresh} (n=${node.n})</span>
      </div>
      <div style="border-left:2px solid rgba(99,102,241,0.3);margin-left:${indent + 12}px;padding-left:12px;">
        <div style="font-size:11px;color:var(--text-muted);margin:2px 0;">✅ True:</div>
        ${buildHTML(node.left, depth + 1)}
        <div style="font-size:11px;color:var(--text-muted);margin:2px 0;">❌ False:</div>
        ${buildHTML(node.right, depth + 1)}
      </div>
    `;
  }

  container.innerHTML = buildHTML(node);
}

// ==========================================
// LEARNING CURVE
// ==========================================
function renderLearningCurve(result) {
  const canvas = $('learningCanvas');
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const pad = { top: 20, right: 30, bottom: 52, left: 60 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  ctx.fillStyle = 'rgba(17,24,39,0.8)';
  ctx.roundRect(0, 0, W, H, 12);
  ctx.fill();

  const { sizes, trainScores, valScores } = result.learningCurve;
  const allScores = [...trainScores, ...valScores].filter(v => isFinite(v));
  const minS = Math.max(0, Math.min(...allScores) - 0.05);
  const maxS = Math.min(1, Math.max(...allScores) + 0.05);
  const range = maxS - minS || 0.1;

  const toX = (i) => pad.left + (i / (sizes.length - 1)) * pw;
  const toY = (s) => pad.top + ph - ((s - minS) / range) * ph;

  // Grid
  ctx.strokeStyle = 'rgba(255,255,255,0.06)';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.top + (i / 4) * ph;
    ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(pad.left + pw, y); ctx.stroke();
  }
  sizes.forEach((_, i) => {
    const x = toX(i);
    ctx.beginPath(); ctx.moveTo(x, pad.top); ctx.lineTo(x, pad.top + ph); ctx.stroke();
  });

  function drawLine(scores, color, label) {
    const validScores = scores.map(s => isFinite(s) ? s : minS);
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.beginPath();
    validScores.forEach((s, i) => {
      const x = toX(i), y = toY(s);
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Dots
    validScores.forEach((s, i) => {
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(toX(i), toY(s), 4.5, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  drawLine(trainScores, '#6366f1', 'Training');
  drawLine(valScores, '#10b981', 'Validation');

  // Axis labels
  ctx.fillStyle = 'rgba(148,163,184,0.9)';
  ctx.font = '12px Inter, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('Training Set Size', pad.left + pw / 2, H - 10);

  const scoreLabel = result.task === 'regression' ? 'R² Score' : 'Accuracy';
  ctx.save();
  ctx.translate(16, pad.top + ph / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(scoreLabel, 0, 0);
  ctx.restore();

  // X tick labels
  ctx.font = '11px Inter, sans-serif';
  sizes.forEach((s, i) => {
    ctx.textAlign = 'center';
    ctx.fillStyle = 'rgba(148,163,184,0.8)';
    ctx.fillText(s, toX(i), pad.top + ph + 16);
  });

  // Y tick labels
  ctx.textAlign = 'right';
  for (let i = 0; i <= 4; i++) {
    const v = minS + (i / 4) * range;
    ctx.fillText(v.toFixed(2), pad.left - 6, toY(v) + 4);
  }

  // Legend
  const legX = pad.left + pw - 140;
  const legY = pad.top + 12;
  ctx.fillStyle = 'rgba(17,24,39,0.9)';
  ctx.roundRect(legX - 10, legY - 6, 150, 52, 8);
  ctx.fill();
  ctx.strokeStyle = 'rgba(255,255,255,0.08)';
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.strokeStyle = '#6366f1'; ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.moveTo(legX, legY + 8); ctx.lineTo(legX + 22, legY + 8); ctx.stroke();
  ctx.fillStyle = '#6366f1';
  ctx.beginPath(); ctx.arc(legX + 11, legY + 8, 4, 0, Math.PI * 2); ctx.fill();

  ctx.strokeStyle = '#10b981'; ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.moveTo(legX, legY + 28); ctx.lineTo(legX + 22, legY + 28); ctx.stroke();
  ctx.fillStyle = '#10b981';
  ctx.beginPath(); ctx.arc(legX + 11, legY + 28, 4, 0, Math.PI * 2); ctx.fill();

  ctx.fillStyle = 'rgba(241,245,249,0.9)';
  ctx.font = '12px Inter, sans-serif';
  ctx.textAlign = 'left';
  ctx.fillText('Training', legX + 28, legY + 13);
  ctx.fillText('Validation', legX + 28, legY + 33);
}
