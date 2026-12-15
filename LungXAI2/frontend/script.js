// API_BASE resolution (priority order):
// 1. window.LUNGXAI_API_BASE  → di-set di index.html untuk override manual (production)
// 2. file:// protocol          → dev mode langsung buka file, pakai localhost
// 3. ""                        → same-origin (backend & frontend 1 domain/port)
const API_BASE = window.LUNGXAI_API_BASE
  ?? (location.protocol === "file:" ? "http://localhost:8000" : "");

const MODEL_KEYS = ["resnet", "dense", "efficient"];
const $ = id => document.getElementById(id);

const imageInput = $("imageInput");
const dropzone = $("dropzone");
const filePreview = $("filePreview");
const previewImage = $("previewImage");
const fileName = $("fileName");
const fileSize = $("fileSize");
const uploadMessage = $("uploadMessage");
const analyzeButton = $("analyzeButton");
const removeImage = $("removeImage");
const toast = $("toast");
const xaiModel = $("xaiModel");

let selectedFile = null;
let previewUrl = null;
let toastTimer;
let backendStatus = null;     // hasil GET /api/status
let predicted = false;        // sudah ada hasil prediksi untuk gambar saat ini?
let fileToken = 0;            // naik setiap ganti gambar (untuk cache & stale-response guard)
let currentMethod = "gradcam";
let explainSeq = 0;
const explainCache = new Map();

/* ------------------------------------------------------------ utilities -- */
function showToast(message) {
  toast.textContent = message;
  toast.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.add("hidden"), 4200);
}

function setBanner(text, isError = false) {
  const banner = $("statusBanner");
  if (!text) { banner.classList.add("hidden"); return; }
  $("statusText").innerHTML = text;
  banner.classList.toggle("error", isError);
  banner.classList.remove("hidden");
}

async function api(path, options) {
  let res;
  try {
    res = await fetch(API_BASE + path, options);
  } catch {
    throw new Error("Cannot reach the backend. Make sure the server is running.");
  }
  if (!res.ok) {
    let detail = `Server error (${res.status})`;
    try { detail = (await res.json()).detail || detail; } catch { /* ignore */ }
    throw new Error(detail);
  }
  return res.json();
}

const pct = v => `${(v * 100).toFixed(1)}%`;

/* ----------------------------------------------------------- file input -- */
function setFile(file) {
  if (!file) return;
  if (!["image/png", "image/jpeg"].includes(file.type)) {
    showToast("Please choose a PNG or JPG/JPEG image.");
    return;
  }
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  selectedFile = file;
  fileToken++;
  previewUrl = URL.createObjectURL(file);
  previewImage.src = previewUrl;
  fileName.textContent = file.name;
  fileSize.textContent = file.size < 1024 * 1024
    ? `${(file.size / 1024).toFixed(1)} KB`
    : `${(file.size / (1024 * 1024)).toFixed(2)} MB`;
  filePreview.classList.remove("hidden");
  dropzone.classList.add("hidden");
  uploadMessage.textContent = "Image selected and ready for analysis.";
  analyzeButton.disabled = false;
  resetOutputs();
}

function isLoaded(key) {
  return !backendStatus || backendStatus.models[key]?.loaded;
}

function resetOutputs() {
  predicted = false;
  explainSeq++;
  MODEL_KEYS.forEach(key => {
    const loaded = isLoaded(key);
    $(`${key}Prediction`).textContent = loaded ? "—" : "Not loaded";
    $(`${key}Confidence`).textContent = "—";
    $(`${key}Bar`).style.width = "0";
    $(`${key}Probs`).innerHTML = "";
    $(`${key}Prediction`).closest(".model-card").classList.toggle("unavailable", !loaded);
  });
  $("modelNotice").classList.remove("hidden");
  showXaiPlaceholder("Visualization preview", "Upload and analyze an image to display the XAI output.");
  $("xaiCaption").textContent = "No visualization available";
  resetEvaluation();
}

function resetEvaluation() {
  document.querySelectorAll(".metric-card[data-metric]").forEach(card => {
    const strong = card.querySelector("strong");
    if (strong) {
      strong.textContent = "—";
      strong.classList.remove("has-value");
    }
    card.querySelector(".metric-detail")?.remove();
  });
}

function showXaiPlaceholder(title, text, spinner = false) {
  const ph = $("xaiPlaceholder");
  ph.classList.remove("hidden");
  $("xaiImage").classList.add("hidden");
  ph.innerHTML = spinner
    ? `<div class="spinner" aria-hidden="true"></div><strong>${title}</strong><span>${text}</span>`
    : `<div class="placeholder-symbol">◎</div><strong>${title}</strong><span>${text}</span>`;
}

imageInput.addEventListener("change", event => setFile(event.target.files[0]));
["dragenter", "dragover"].forEach(name => dropzone.addEventListener(name, event => {
  event.preventDefault();
  dropzone.classList.add("dragover");
}));
["dragleave", "drop"].forEach(name => dropzone.addEventListener(name, event => {
  event.preventDefault();
  dropzone.classList.remove("dragover");
}));
dropzone.addEventListener("drop", event => setFile(event.dataTransfer.files[0]));

removeImage.addEventListener("click", () => {
  selectedFile = null;
  fileToken++;
  explainCache.clear();
  imageInput.value = "";
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  filePreview.classList.add("hidden");
  dropzone.classList.remove("hidden");
  uploadMessage.textContent = "No image selected yet.";
  analyzeButton.disabled = true;
  resetOutputs();
});

/* -------------------------------------------------------------- predict -- */
function renderPredictions(results) {
  MODEL_KEYS.forEach(key => {
    const r = results[key];
    const card = $(`${key}Prediction`).closest(".model-card");
    if (!r || !r.available) {
      $(`${key}Prediction`).textContent = "Not loaded";
      card.classList.add("unavailable");
      return;
    }
    card.classList.remove("unavailable");
    $(`${key}Prediction`).textContent = r.prediction;
    $(`${key}Confidence`).textContent = pct(r.confidence);
    $(`${key}Bar`).style.width = pct(r.confidence);
    $(`${key}Probs`).innerHTML = Object.entries(r.probabilities)
      .map(([name, p]) => `<li class="${name === r.prediction ? "top" : ""}"><span>${name}</span><span>${pct(p)}</span></li>`)
      .join("");
  });
  $("modelNotice").classList.add("hidden");
}

analyzeButton.addEventListener("click", async () => {
  if (!selectedFile) return;
  const token = fileToken;
  analyzeButton.disabled = true;
  analyzeButton.classList.add("loading");
  analyzeButton.firstChild.textContent = "Analyzing… ";
  try {
    const body = new FormData();
    body.append("image", selectedFile);
    const res = await api("/api/predict", { method: "POST", body });
    if (token !== fileToken) return;       // gambar diganti saat menunggu
    renderPredictions(res.results);
    if (res.evaluation) {
      applyEvaluation(res.evaluation);
    }
    predicted = true;
    $("results").scrollIntoView({ behavior: "smooth", block: "start" });
    loadExplanation();
  } catch (err) {
    showToast(err.message);
  } finally {
    analyzeButton.disabled = !selectedFile;
    analyzeButton.classList.remove("loading");
    analyzeButton.firstChild.textContent = "Analyze image ";
  }
});

/* ------------------------------------------------------------------ XAI -- */
const methodContent = {
  gradcam: {
    tag: "GRAD-CAM",
    title: "Gradient-weighted Class Activation Mapping",
    description: "Grad-CAM highlights image regions that contribute to a selected class prediction by using gradients flowing into the final convolutional layer."
  },
  gradcampp: {
    tag: "GRAD-CAM++",
    title: "Improved Class Activation Mapping",
    description: "Grad-CAM++ provides a refined localization map using weighted positive partial derivatives, which can help highlight multiple relevant regions."
  },
  lime: {
    tag: "LIME",
    title: "Local Interpretable Model-agnostic Explanations",
    description: "LIME explains an individual prediction by perturbing image superpixels and identifying regions that locally influence the model output. Outlined (yellow) regions support the predicted class."
  }
};

async function loadExplanation() {
  if (!selectedFile || !predicted) return;
  const model = xaiModel.value;
  const method = currentMethod;
  if (!isLoaded(model)) {
    showXaiPlaceholder("Model not loaded", "Add this model's .keras file to the models/ folder and restart the server.");
    $("xaiCaption").textContent = "No visualization available";
    return;
  }
  const key = `${fileToken}|${model}|${method}`;
  const seq = ++explainSeq;

  let data = explainCache.get(key);
  if (!data) {
    const slow = method === "lime" ? "LIME runs many perturbations and can take up to a minute on CPU." : "This usually takes a few seconds.";
    showXaiPlaceholder("Generating explanation…", slow, true);
    $("xaiCaption").textContent = "Generating…";
    try {
      const body = new FormData();
      body.append("image", selectedFile);
      body.append("model", model);
      body.append("method", method);
      data = await api("/api/explain", { method: "POST", body });
      explainCache.set(key, data);
    } catch (err) {
      if (seq !== explainSeq) return;
      showXaiPlaceholder("Could not generate explanation", err.message);
      $("xaiCaption").textContent = "No visualization available";
      return;
    }
  }
  if (seq !== explainSeq) return;           // user sudah pindah tab/model

  $("xaiImage").src = data.image;
  $("xaiImage").classList.remove("hidden");
  $("xaiPlaceholder").classList.add("hidden");
  $("xaiCaption").textContent =
    `${methodContent[method].tag} · ${data.model} · explained class: ${data.target_class} (${pct(data.confidence)})`;
}

document.querySelectorAll(".tab").forEach(tab => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(item => {
      item.classList.remove("active");
      item.setAttribute("aria-selected", "false");
    });
    tab.classList.add("active");
    tab.setAttribute("aria-selected", "true");
    currentMethod = tab.dataset.method;
    const content = methodContent[currentMethod];
    $("methodTag").textContent = content.tag;
    $("methodTitle").textContent = content.title;
    $("methodDescription").textContent = content.description;
    loadExplanation();
  });
});

xaiModel.addEventListener("change", loadExplanation);

/* --------------------------------------------------------- status / eval -- */
function applyStatus(status) {
  backendStatus = status;
  [...xaiModel.options].forEach(opt => {
    const loaded = status.models[opt.value]?.loaded;
    opt.disabled = !loaded;
    opt.textContent = status.models[opt.value].label + (loaded ? "" : " (not loaded)");
  });
  if (xaiModel.selectedOptions[0]?.disabled) {
    const firstLoaded = [...xaiModel.options].find(o => !o.disabled);
    if (firstLoaded) xaiModel.value = firstLoaded.value;
  }
  const notes = [];
  const missing = Object.values(status.models).filter(m => !m.loaded);
  if (missing.length) {
    notes.push(`Not loaded: ${missing.map(m => `<strong>${m.label}</strong> (<code>models/${m.file}</code>)`).join(", ")}.`);
  }
  if (!status.labels_configured) {
    notes.push("Class names are still placeholders — set <code>CLASS_NAMES</code> in <code>backend/config.py</code>.");
  }
  setBanner(notes.join(" "), false);
  resetOutputs();
}

const METRIC_LABELS = { resnet: "ResNet50", dense: "DenseNet121", efficient: "EfficientNetB0" };
const fmt = v => typeof v === "number" ? v.toFixed(3) : String(v);

function applyEvaluation(metrics) {
  document.querySelectorAll(".metric-card[data-metric]").forEach(card => {
    const value = metrics[card.dataset.metric];
    const strong = card.querySelector("strong");
    card.querySelector(".metric-detail")?.remove();
    if (value === null || value === undefined) { strong.textContent = "—"; strong.classList.remove("has-value"); return; }
    strong.classList.add("has-value");
    if (typeof value === "object") {
      // {"resnet": 0.81, "dense": 0.77, ...} → tampilkan per model
      strong.textContent = "";
      const detail = document.createElement("div");
      detail.className = "metric-detail";
      detail.innerHTML = Object.entries(value)
        .map(([k, v]) => `${METRIC_LABELS[k] || k}: <b>${v === null ? "—" : fmt(v)}</b>`).join("<br>");
      card.insertBefore(detail, card.querySelector("small"));
    } else {
      strong.textContent = fmt(value);
    }
  });
}

async function loadEvaluation() {
  try {
    const data = await api("/api/evaluation");
    applyEvaluation(data.metrics || {});
  } catch (err) {
    console.warn("Could not load evaluation metrics:", err);
  }
}

async function init() {
  resetOutputs();
  try {
    applyStatus(await api("/api/status"));
  } catch (err) {
    setBanner(`${err.message} Start it with <code>uvicorn app:app --port 8000</code> inside <code>backend/</code>.`, true);
  }
}
init();

