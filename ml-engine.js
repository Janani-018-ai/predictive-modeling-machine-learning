/**
 * ml-engine.js
 * Pure JavaScript implementation of ML algorithms:
 * - Logistic Regression (for classification) / Linear Regression (for regression)
 * - Decision Tree
 * - Random Forest (ensemble of Decision Trees)
 * 
 * Also includes synthetic dataset generators and evaluation metrics.
 */

'use strict';

// ==========================================
// UTILITY FUNCTIONS
// ==========================================

const MLUtils = {
  // Seeded pseudo-random number generator (mulberry32)
  seededRNG(seed) {
    let s = seed;
    return function () {
      s |= 0; s = s + 0x6D2B79F5 | 0;
      let t = Math.imul(s ^ s >>> 15, 1 | s);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  },

  // Shuffle array with seeded RNG
  shuffle(arr, rng) {
    const a = [...arr];
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
  },

  // Train/test split
  trainTestSplit(X, y, testRatio, seed) {
    const rng = MLUtils.seededRNG(seed);
    const n = X.length;
    const indices = MLUtils.shuffle([...Array(n).keys()], rng);
    const splitIdx = Math.floor(n * (1 - testRatio));
    const trainIdx = indices.slice(0, splitIdx);
    const testIdx = indices.slice(splitIdx);
    return {
      XTrain: trainIdx.map(i => X[i]),
      yTrain: trainIdx.map(i => y[i]),
      XTest: testIdx.map(i => X[i]),
      yTest: testIdx.map(i => y[i]),
    };
  },

  // Normalize features (min-max)
  normalize(X) {
    const nFeats = X[0].length;
    const mins = Array(nFeats).fill(Infinity);
    const maxs = Array(nFeats).fill(-Infinity);
    for (const row of X) {
      for (let j = 0; j < nFeats; j++) {
        if (row[j] < mins[j]) mins[j] = row[j];
        if (row[j] > maxs[j]) maxs[j] = row[j];
      }
    }
    const Xnorm = X.map(row =>
      row.map((v, j) => maxs[j] === mins[j] ? 0 : (v - mins[j]) / (maxs[j] - mins[j]))
    );
    return { Xnorm, mins, maxs };
  },

  normalizeWith(X, mins, maxs) {
    return X.map(row =>
      row.map((v, j) => maxs[j] === mins[j] ? 0 : (v - mins[j]) / (maxs[j] - mins[j]))
    );
  },

  // Dot product
  dot(a, b) {
    return a.reduce((s, v, i) => s + v * b[i], 0);
  },

  // Sigmoid
  sigmoid(z) {
    return 1 / (1 + Math.exp(-Math.max(-500, Math.min(500, z))));
  },

  // Softmax
  softmax(z) {
    const mx = Math.max(...z);
    const exp = z.map(v => Math.exp(v - mx));
    const sum = exp.reduce((a, b) => a + b, 0);
    return exp.map(v => v / sum);
  },

  // Mode (most frequent element)
  mode(arr) {
    const counts = {};
    arr.forEach(v => counts[v] = (counts[v] || 0) + 1);
    return +Object.keys(counts).reduce((a, b) => counts[a] > counts[b] ? a : b);
  },

  // Mean
  mean(arr) {
    return arr.reduce((a, b) => a + b, 0) / arr.length;
  },

  // Variance
  variance(arr) {
    const m = MLUtils.mean(arr);
    return MLUtils.mean(arr.map(v => (v - m) ** 2));
  },

  // Gini impurity
  gini(y) {
    if (!y.length) return 0;
    const classes = {};
    y.forEach(v => classes[v] = (classes[v] || 0) + 1);
    let g = 1;
    for (const k in classes) g -= (classes[k] / y.length) ** 2;
    return g;
  },

  // Entropy
  entropy(y) {
    if (!y.length) return 0;
    const counts = {};
    y.forEach(v => counts[v] = (counts[v] || 0) + 1);
    let e = 0;
    for (const k in counts) {
      const p = counts[k] / y.length;
      if (p > 0) e -= p * Math.log2(p);
    }
    return e;
  },

  // MSE
  mse(yTrue, yPred) {
    return MLUtils.mean(yTrue.map((v, i) => (v - yPred[i]) ** 2));
  },

  // R² score
  r2(yTrue, yPred) {
    const meanY = MLUtils.mean(yTrue);
    const ssTot = yTrue.reduce((s, v) => s + (v - meanY) ** 2, 0);
    const ssRes = yTrue.reduce((s, v, i) => s + (v - yPred[i]) ** 2, 0);
    return ssTot === 0 ? 1 : 1 - ssRes / ssTot;
  },

  // Unique values
  unique(arr) {
    return [...new Set(arr)].sort((a, b) => a - b);
  },

  // Column of 2D array
  col(X, j) {
    return X.map(row => row[j]);
  },
};


// ==========================================
// LOGISTIC REGRESSION (multi-class OvR)
// ==========================================

class LogisticRegression {
  constructor({ learningRate = 0.1, maxIter = 500, C = 1.0 } = {}) {
    this.lr = learningRate;
    this.maxIter = maxIter;
    this.C = C;
    this.weights = null;
    this.biases = null;
    this.classes = null;
    this.featureImportance = null;
  }

  fit(X, y) {
    this.classes = MLUtils.unique(y);
    const K = this.classes.length;
    const n = X.length;
    const d = X[0].length;
    this.weights = Array.from({ length: K }, () => Array(d).fill(0));
    this.biases = Array(K).fill(0);

    // One-vs-Rest binary logistic regression
    for (let k = 0; k < K; k++) {
      const yBin = y.map(label => label === this.classes[k] ? 1 : 0);
      const w = this.weights[k];

      for (let iter = 0; iter < this.maxIter; iter++) {
        const dw = Array(d).fill(0);
        let db = 0;
        for (let i = 0; i < n; i++) {
          const z = MLUtils.dot(X[i], w) + this.biases[k];
          const pred = MLUtils.sigmoid(z);
          const err = pred - yBin[i];
          for (let j = 0; j < d; j++) dw[j] += err * X[i][j];
          db += err;
        }
        // L2 regularization
        for (let j = 0; j < d; j++) {
          w[j] -= this.lr * (dw[j] / n + w[j] / (this.C * n));
        }
        this.biases[k] -= this.lr * db / n;
      }
    }

    // Feature importance = mean |weight| across classes
    this.featureImportance = Array(d).fill(0);
    for (let k = 0; k < K; k++) {
      for (let j = 0; j < d; j++) {
        this.featureImportance[j] += Math.abs(this.weights[k][j]);
      }
    }
    const maxFI = Math.max(...this.featureImportance);
    if (maxFI > 0) this.featureImportance = this.featureImportance.map(v => v / maxFI);
  }

  predictProba(X) {
    return X.map(row => {
      const scores = this.classes.map((_, k) =>
        MLUtils.sigmoid(MLUtils.dot(row, this.weights[k]) + this.biases[k])
      );
      const sum = scores.reduce((a, b) => a + b, 0);
      return scores.map(s => s / sum);
    });
  }

  predict(X) {
    const probas = this.predictProba(X);
    return probas.map(p => {
      const maxIdx = p.indexOf(Math.max(...p));
      return this.classes[maxIdx];
    });
  }
}

// Linear Regression (for regression tasks)
class LinearRegression {
  constructor({ learningRate = 0.05, maxIter = 1000 } = {}) {
    this.lr = learningRate;
    this.maxIter = maxIter;
    this.weights = null;
    this.bias = 0;
    this.featureImportance = null;
  }

  fit(X, y) {
    const n = X.length;
    const d = X[0].length;
    this.weights = Array(d).fill(0);
    this.bias = 0;

    for (let iter = 0; iter < this.maxIter; iter++) {
      const dw = Array(d).fill(0);
      let db = 0;
      for (let i = 0; i < n; i++) {
        const pred = MLUtils.dot(X[i], this.weights) + this.bias;
        const err = pred - y[i];
        for (let j = 0; j < d; j++) dw[j] += err * X[i][j];
        db += err;
      }
      for (let j = 0; j < d; j++) this.weights[j] -= this.lr * dw[j] / n;
      this.bias -= this.lr * db / n;
    }

    const maxW = Math.max(...this.weights.map(Math.abs));
    this.featureImportance = this.weights.map(w => maxW > 0 ? Math.abs(w) / maxW : 0);
  }

  predict(X) {
    return X.map(row => MLUtils.dot(row, this.weights) + this.bias);
  }
}


// ==========================================
// DECISION TREE
// ==========================================

class DecisionTree {
  constructor({
    maxDepth = 5,
    minSamplesSplit = 2,
    criterion = 'gini',
    task = 'classification'
  } = {}) {
    this.maxDepth = maxDepth;
    this.minSamplesSplit = minSamplesSplit;
    this.criterion = criterion;
    this.task = task;
    this.root = null;
    this.nFeatures = 0;
    this.featureImportance = null;
    this._importances = null;
  }

  _impurity(y) {
    if (this.task === 'regression') return MLUtils.variance(y);
    return this.criterion === 'entropy' ? MLUtils.entropy(y) : MLUtils.gini(y);
  }

  _bestSplit(X, y, featIndices) {
    let bestGain = -Infinity, bestFeat = -1, bestThresh = null;
    const impurity = this._impurity(y);
    const n = y.length;

    for (const feat of featIndices) {
      const vals = X.map(row => row[feat]);
      const sorted = [...new Set(vals)].sort((a, b) => a - b);
      for (let i = 0; i < sorted.length - 1; i++) {
        const thresh = (sorted[i] + sorted[i + 1]) / 2;
        const leftMask = X.map((_, idx) => X[idx][feat] <= thresh);
        const leftY = y.filter((_, idx) => leftMask[idx]);
        const rightY = y.filter((_, idx) => !leftMask[idx]);
        if (!leftY.length || !rightY.length) continue;
        const gain = impurity
          - (leftY.length / n) * this._impurity(leftY)
          - (rightY.length / n) * this._impurity(rightY);
        if (gain > bestGain) {
          bestGain = gain;
          bestFeat = feat;
          bestThresh = thresh;
        }
      }
    }
    return { feat: bestFeat, thresh: bestThresh, gain: bestGain };
  }

  _build(X, y, depth) {
    const n = y.length;

    // Leaf conditions
    if (depth >= this.maxDepth || n < this.minSamplesSplit) {
      return this._leaf(y);
    }
    if (this.task === 'classification' && MLUtils.unique(y).length === 1) {
      return this._leaf(y);
    }

    const featIndices = [...Array(this.nFeatures).keys()];
    const { feat, thresh, gain } = this._bestSplit(X, y, featIndices);

    if (feat === -1 || gain <= 0) return this._leaf(y);

    // Track importance
    this._importances[feat] += gain * n;

    const leftMask = X.map(row => row[feat] <= thresh);
    const XLeft = X.filter((_, i) => leftMask[i]);
    const yLeft = y.filter((_, i) => leftMask[i]);
    const XRight = X.filter((_, i) => !leftMask[i]);
    const yRight = y.filter((_, i) => !leftMask[i]);

    return {
      feat, thresh, gain, n,
      left: this._build(XLeft, yLeft, depth + 1),
      right: this._build(XRight, yRight, depth + 1),
    };
  }

  _leaf(y) {
    if (this.task === 'regression') {
      return { leaf: true, value: MLUtils.mean(y), n: y.length };
    }
    return { leaf: true, value: MLUtils.mode(y), n: y.length, dist: y };
  }

  fit(X, y) {
    this.nFeatures = X[0].length;
    this._importances = Array(this.nFeatures).fill(0);
    this.root = this._build(X, y, 0);
    const total = this._importances.reduce((a, b) => a + b, 0);
    this.featureImportance = total > 0
      ? this._importances.map(v => v / total)
      : Array(this.nFeatures).fill(1 / this.nFeatures);
  }

  _predict1(node, row) {
    if (node.leaf) return node.value;
    return row[node.feat] <= node.thresh
      ? this._predict1(node.left, row)
      : this._predict1(node.right, row);
  }

  predict(X) {
    return X.map(row => this._predict1(this.root, row));
  }

  // Get tree structure for visualization (up to 3 levels)
  getTreeStructure(node = this.root, depth = 0, maxDepth = 3) {
    if (!node || depth > maxDepth) return null;
    if (node.leaf) return { type: 'leaf', value: node.value, n: node.n };
    return {
      type: 'split',
      feat: node.feat,
      thresh: node.thresh.toFixed(3),
      n: node.n,
      left: this.getTreeStructure(node.left, depth + 1, maxDepth),
      right: this.getTreeStructure(node.right, depth + 1, maxDepth),
    };
  }
}


// ==========================================
// RANDOM FOREST
// ==========================================

class RandomForest {
  constructor({
    nEstimators = 20,
    maxDepth = 6,
    minSamplesSplit = 2,
    task = 'classification',
    seed = 42
  } = {}) {
    this.nEstimators = nEstimators;
    this.maxDepth = maxDepth;
    this.minSamplesSplit = minSamplesSplit;
    this.task = task;
    this.seed = seed;
    this.trees = [];
    this.featureImportance = null;
  }

  _bootstrap(X, y, rng) {
    const n = X.length;
    const XB = [], yB = [];
    for (let i = 0; i < n; i++) {
      const idx = Math.floor(rng() * n);
      XB.push(X[idx]);
      yB.push(y[idx]);
    }
    return { XB, yB };
  }

  fit(X, y) {
    const rng = MLUtils.seededRNG(this.seed);
    const nFeats = X[0].length;
    this.trees = [];

    for (let t = 0; t < this.nEstimators; t++) {
      const { XB, yB } = this._bootstrap(X, y, rng);
      const tree = new DecisionTree({
        maxDepth: this.maxDepth,
        minSamplesSplit: this.minSamplesSplit,
        task: this.task,
      });
      tree.fit(XB, yB);
      this.trees.push(tree);
    }

    // Average feature importance
    const nF = nFeats;
    const fi = Array(nF).fill(0);
    for (const tree of this.trees) {
      for (let j = 0; j < nF; j++) fi[j] += tree.featureImportance[j];
    }
    const total = fi.reduce((a, b) => a + b, 0);
    this.featureImportance = total > 0 ? fi.map(v => v / total) : Array(nF).fill(1 / nF);
  }

  predict(X) {
    const preds = this.trees.map(tree => tree.predict(X));
    return X.map((_, i) => {
      const votes = preds.map(p => p[i]);
      if (this.task === 'classification') return MLUtils.mode(votes);
      return MLUtils.mean(votes);
    });
  }

  predictProba(X, classes) {
    const K = classes.length;
    // For binary/multi-class: vote fraction
    return X.map((_, i) => {
      const votes = this.trees.map(t => t.predict([X[i]])[0]);
      const counts = Array(K).fill(0);
      votes.forEach(v => {
        const idx = classes.indexOf(v);
        if (idx >= 0) counts[idx]++;
      });
      return counts.map(c => c / this.trees.length);
    });
  }
}


// ==========================================
// EVALUATION METRICS
// ==========================================

const Metrics = {
  accuracy(yTrue, yPred) {
    return yTrue.filter((v, i) => v === yPred[i]).length / yTrue.length;
  },

  confusionMatrix(yTrue, yPred, classes) {
    const K = classes.length;
    const cm = Array.from({ length: K }, () => Array(K).fill(0));
    yTrue.forEach((v, i) => {
      const trueIdx = classes.indexOf(v);
      const predIdx = classes.indexOf(yPred[i]);
      if (trueIdx >= 0 && predIdx >= 0) cm[trueIdx][predIdx]++;
    });
    return cm;
  },

  // Per-class precision, recall, f1
  classificationReport(yTrue, yPred, classes) {
    return classes.map(cls => {
      const tp = yTrue.filter((v, i) => v === cls && yPred[i] === cls).length;
      const fp = yTrue.filter((v, i) => v !== cls && yPred[i] === cls).length;
      const fn = yTrue.filter((v, i) => v === cls && yPred[i] !== cls).length;
      const support = yTrue.filter(v => v === cls).length;
      const precision = tp + fp === 0 ? 0 : tp / (tp + fp);
      const recall = tp + fn === 0 ? 0 : tp / (tp + fn);
      const f1 = precision + recall === 0 ? 0 : 2 * precision * recall / (precision + recall);
      return { cls, precision, recall, f1, support };
    });
  },

  // Macro-averaged metrics
  macroAvg(report) {
    const n = report.length;
    return {
      precision: report.reduce((s, r) => s + r.precision, 0) / n,
      recall: report.reduce((s, r) => s + r.recall, 0) / n,
      f1: report.reduce((s, r) => s + r.f1, 0) / n,
    };
  },

  // ROC curve (binary, or OvR for multi-class using class 0 vs rest)
  rocCurve(yTrue, yScore, posClass) {
    // yScore = probability for positive class
    const n = yTrue.length;
    const paired = yTrue.map((y, i) => ({ score: yScore[i], label: y === posClass ? 1 : 0 }));
    paired.sort((a, b) => b.score - a.score);

    const P = paired.filter(p => p.label === 1).length;
    const N = n - P;
    if (P === 0 || N === 0) return { fpr: [0, 1], tpr: [0, 1], auc: 0.5 };

    const points = [{ fpr: 0, tpr: 0 }];
    let tp = 0, fp = 0;
    paired.forEach(p => {
      if (p.label === 1) tp++;
      else fp++;
      points.push({ fpr: fp / N, tpr: tp / P });
    });
    points.push({ fpr: 1, tpr: 1 });

    // Trapezoidal AUC
    let auc = 0;
    for (let i = 1; i < points.length; i++) {
      auc += (points[i].fpr - points[i - 1].fpr) * (points[i].tpr + points[i - 1].tpr) / 2;
    }

    return {
      fpr: points.map(p => p.fpr),
      tpr: points.map(p => p.tpr),
      auc: Math.abs(auc),
    };
  },
};


// ==========================================
// SYNTHETIC DATASETS
// ==========================================

const Datasets = {
  // Iris (simulated)
  iris(seed = 42) {
    const rng = MLUtils.seededRNG(seed);
    const n = 150;
    const featureNames = ['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width'];
    const classNames = ['Setosa', 'Versicolor', 'Virginica'];

    // Class centroids and spreads
    const specs = [
      { means: [5.0, 3.4, 1.5, 0.2], stds: [0.35, 0.38, 0.17, 0.11] },
      { means: [5.9, 2.8, 4.3, 1.3], stds: [0.5, 0.3, 0.47, 0.2] },
      { means: [6.6, 3.0, 5.5, 2.0], stds: [0.63, 0.32, 0.55, 0.27] },
    ];

    const X = [], y = [];
    specs.forEach((spec, cls) => {
      for (let i = 0; i < 50; i++) {
        X.push(spec.means.map((m, j) => m + (rng() - 0.5) * spec.stds[j] * 3));
        y.push(cls);
      }
    });

    return { X, y, featureNames, classNames, task: 'classification', name: 'Iris Flower' };
  },

  // Diabetes (classification)
  diabetes(seed = 42) {
    const rng = MLUtils.seededRNG(seed);
    const n = 768;
    const featureNames = ['Pregnancies', 'Glucose', 'Blood Pressure', 'Skin Thickness', 'Insulin', 'BMI', 'DPF', 'Age'];
    const classNames = ['No Diabetes', 'Diabetes'];

    const specs = {
      0: { means: [3.3, 109, 68, 19, 68, 30.3, 0.43, 31], stds: [3.0, 26, 18, 15, 98, 7.7, 0.30, 11.7] },
      1: { means: [4.9, 141, 70, 22, 100, 35.1, 0.55, 37], stds: [3.7, 31, 21, 17, 138, 7.3, 0.37, 10.9] },
    };

    const X = [], y = [];
    for (let i = 0; i < n; i++) {
      const cls = rng() < 0.35 ? 1 : 0;
      const spec = specs[cls];
      X.push(spec.means.map((m, j) => Math.max(0, m + (rng() * 2 - 1) * spec.stds[j] * 1.5)));
      y.push(cls);
    }
    return { X, y, featureNames, classNames, task: 'classification', name: 'Diabetes Risk' };
  },

  // Housing prices (regression)
  housing(seed = 42) {
    const rng = MLUtils.seededRNG(seed);
    const n = 506;
    const featureNames = ['Crime Rate', 'Zoning', 'Industry', 'Charles River', 'NOX', 'Rooms', 'Age', 'Distance', 'Highway', 'Tax', 'Pupil-Teacher', 'Black Pop', 'LSTAT'];

    const X = [], y = [];
    for (let i = 0; i < n; i++) {
      const rooms = 3 + rng() * 5;
      const crime = Math.pow(rng(), 3) * 80;
      const lstat = rng() * 35;
      const dist = 1 + rng() * 11;
      const nox = 0.3 + rng() * 0.5;
      const tax = 200 + rng() * 500;
      const age = rng() * 100;
      const row = [
        crime, rng() * 100, rng() * 27, rng() < 0.07 ? 1 : 0,
        nox, rooms, age, dist,
        Math.floor(rng() * 24) + 1, tax, 14 + rng() * 8,
        100 * rng(), lstat
      ];
      // House price model
      const price = 35 + 5 * rooms - 0.5 * lstat - 0.1 * crime - 8 * nox + (rng() * 2 - 1) * 5;
      X.push(row);
      y.push(Math.max(5, price));
    }
    return { X, y, featureNames, classNames: null, task: 'regression', name: 'Housing Prices' };
  },

  // Breast cancer (binary classification)
  cancer(seed = 42) {
    const rng = MLUtils.seededRNG(seed);
    const n = 569;
    const featureNames = ['Mean Radius', 'Mean Texture', 'Mean Perimeter', 'Mean Area', 'Smoothness', 'Compactness', 'Concavity', 'Concave Points', 'Symmetry', 'Fractal Dim',
      'Radius SE', 'Texture SE', 'Perimeter SE', 'Area SE', 'Smoothness SE', 'Compactness SE', 'Concavity SE', 'Concave Points SE', 'Symmetry SE', 'Fractal Dim SE',
      'Worst Radius', 'Worst Texture', 'Worst Perimeter', 'Worst Area', 'Worst Smooth', 'Worst Compact', 'Worst Concave', 'Worst Concave Pts', 'Worst Symmetry', 'Worst Fractal'];
    const classNames = ['Malignant', 'Benign'];

    const specs = {
      0: { means: [17.5, 21.6, 115, 978, 0.10, 0.15, 0.16, 0.09, 0.19, 0.06, 0.62, 1.22, 4.3, 68.9, 0.007, 0.03, 0.04, 0.015, 0.02, 0.004, 21.1, 29.3, 141, 1389, 0.14, 0.36, 0.45, 0.19, 0.31, 0.09], stds: [3.2, 4.0, 22, 368, 0.01, 0.05, 0.08, 0.04, 0.03, 0.008, 0.28, 0.55, 2.0, 48, 0.003, 0.02, 0.04, 0.01, 0.009, 0.002, 3.9, 5.7, 26, 490, 0.02, 0.12, 0.18, 0.07, 0.06, 0.016] },
      1: { means: [12.1, 17.9, 78.2, 462, 0.09, 0.08, 0.05, 0.03, 0.18, 0.06, 0.28, 1.22, 2.0, 25.0, 0.007, 0.02, 0.02, 0.009, 0.02, 0.003, 13.7, 23.0, 87.1, 558, 0.12, 0.16, 0.17, 0.07, 0.27, 0.08], stds: [1.8, 3.7, 12.4, 135, 0.01, 0.03, 0.04, 0.018, 0.027, 0.007, 0.10, 0.55, 0.9, 17, 0.003, 0.017, 0.025, 0.008, 0.007, 0.002, 2.4, 5.9, 17, 205, 0.02, 0.07, 0.12, 0.045, 0.05, 0.013] },
    };

    const X = [], y = [];
    for (let i = 0; i < n; i++) {
      const cls = rng() < 0.37 ? 0 : 1;
      const spec = specs[cls];
      X.push(spec.means.map((m, j) => Math.max(0, m + (rng() * 2 - 1) * spec.stds[j] * 2)));
      y.push(cls);
    }
    return { X, y, featureNames, classNames, task: 'classification', name: 'Breast Cancer' };
  },

  get(name, seed = 42) {
    return Datasets[name](seed);
  }
};


// ==========================================
// MAIN TRAINING FUNCTION
// ==========================================

function trainModel({ datasetName, algoName, hyperparams, testRatio, seed }) {
  const ds = Datasets.get(datasetName, seed);
  const { X, y, featureNames, classNames, task } = ds;

  // Normalize
  const { Xnorm, mins, maxs } = MLUtils.normalize(X);

  // Split
  const { XTrain, yTrain, XTest, yTest } = MLUtils.trainTestSplit(Xnorm, y, testRatio, seed);

  // Build model
  let model;
  let params = hyperparams || {};

  if (algoName === 'lr') {
    if (task === 'regression') {
      model = new LinearRegression({ learningRate: params.lr || 0.05, maxIter: params.maxIter || 1000 });
    } else {
      model = new LogisticRegression({ learningRate: params.lr || 0.1, maxIter: params.maxIter || 500, C: params.C || 1.0 });
    }
  } else if (algoName === 'dt') {
    model = new DecisionTree({
      maxDepth: params.maxDepth || 5,
      minSamplesSplit: params.minSamplesSplit || 2,
      criterion: params.criterion || 'gini',
      task,
    });
  } else if (algoName === 'rf') {
    model = new RandomForest({
      nEstimators: params.nEstimators || 20,
      maxDepth: params.maxDepth || 6,
      minSamplesSplit: params.minSamplesSplit || 2,
      task,
      seed,
    });
  }

  model.fit(XTrain, yTrain);
  const yPred = model.predict(XTest);

  const result = {
    task,
    featureNames,
    classNames,
    yTest,
    yPred,
    featureImportance: model.featureImportance,
    XTest, // normalized test features
    trainSize: XTrain.length,
    testSize: XTest.length,
    datasetName: ds.name,
  };

  if (task === 'classification') {
    const classes = classNames ? classNames.map((_, i) => i) : MLUtils.unique(y);
    result.classes = classes;
    result.classNames = classNames || classes.map(c => `Class ${c}`);
    result.accuracy = Metrics.accuracy(yTest, yPred);
    result.cm = Metrics.confusionMatrix(yTest, yPred, classes);
    result.report = Metrics.classificationReport(yTest, yPred, classes);
    result.macro = Metrics.macroAvg(result.report);

    // ROC (binary: use positive class probabilities; multi-class: class 0 vs rest)
    let yScore;
    const posClass = classes[1] ?? classes[0];
    if (model.predictProba) {
      const probas = model.predictProba(XTest);
      yScore = probas.map(p => p[1] ?? p[0]);
    } else if (model.trees) {
      // Random Forest
      const probas = model.predictProba(XTest, classes);
      yScore = probas.map(p => p[Math.min(1, p.length - 1)]);
    } else {
      yScore = yPred.map(v => v === posClass ? 1 : 0);
    }
    result.roc = Metrics.rocCurve(yTest, yScore, posClass);

    // Decision tree structure
    if (algoName === 'dt') {
      result.treeStructure = model.getTreeStructure();
    }
  } else {
    result.mse = MLUtils.mse(yTest, yPred);
    result.rmse = Math.sqrt(result.mse);
    result.r2 = MLUtils.r2(yTest, yPred);
    result.mae = MLUtils.mean(yTest.map((v, i) => Math.abs(v - yPred[i])));
  }

  // Learning curve (subsample training)
  result.learningCurve = computeLearningCurve({
    X: Xnorm, y, task, algoName, params, seed,
    sizes: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    testRatio,
  });

  return result;
}

function computeLearningCurve({ X, y, task, algoName, params, seed, sizes, testRatio }) {
  const rng = MLUtils.seededRNG(seed);
  const split = MLUtils.trainTestSplit(X, y, testRatio, seed);
  const { XTrain, yTrain, XTest, yTest } = split;

  const trainScores = [], valScores = [];

  for (const frac of sizes) {
    const n = Math.max(2, Math.floor(XTrain.length * frac));
    const XSub = XTrain.slice(0, n);
    const ySub = yTrain.slice(0, n);

    let m;
    if (algoName === 'lr') {
      m = task === 'regression'
        ? new LinearRegression({ learningRate: params.lr || 0.05, maxIter: Math.min(params.maxIter || 500, 300) })
        : new LogisticRegression({ learningRate: params.lr || 0.1, maxIter: Math.min(params.maxIter || 300, 200) });
    } else if (algoName === 'dt') {
      m = new DecisionTree({ maxDepth: params.maxDepth || 5, task });
    } else {
      m = new RandomForest({ nEstimators: Math.min(params.nEstimators || 10, 10), maxDepth: params.maxDepth || 5, task, seed });
    }

    m.fit(XSub, ySub);
    const trainPred = m.predict(XSub);
    const testPred = m.predict(XTest);

    if (task === 'classification') {
      trainScores.push(Metrics.accuracy(ySub, trainPred));
      valScores.push(Metrics.accuracy(yTest, testPred));
    } else {
      trainScores.push(MLUtils.r2(ySub, trainPred));
      valScores.push(MLUtils.r2(yTest, testPred));
    }
  }
  return { sizes: sizes.map(s => Math.floor(XTrain.length * s)), trainScores, valScores };
}
