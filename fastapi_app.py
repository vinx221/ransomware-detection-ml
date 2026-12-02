"""
Ransomware Detection API — v7.0
Improvements:
  - Confidence scores from predict_proba (XGBoost + RandomForest)
  - Ensemble / majority-vote verdict
  - File-upload endpoint now extracts PE features via pefile
  - Config via environment variables (no hardcoded paths)
  - Structured JSON API endpoint (/api/predict) alongside HTML UI
  - Graceful model-load errors with clear messages
  - Input validation & sanitisation
  - Fully redesigned dark-terminal UI
"""

import os
import io
import hashlib
import logging
import tempfile

import joblib
import numpy as np
import pandas as pd
import pefile
from fastapi import FastAPI, HTTPException, Form, File, UploadFile, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# ── Config from environment (set these in your shell or .env) ─────────────────
MODEL_DIR   = os.getenv("MODEL_DIR", "ml_models")
DATASET_PATH = os.getenv("DATASET_PATH", os.path.join(MODEL_DIR, "ransomware.csv"))

XGB_PATH    = os.path.join(MODEL_DIR, "xgb_ransomware_model.pkl")
RF_PATH     = os.path.join(MODEL_DIR, "rf_ransomware_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

# ── Load models ────────────────────────────────────────────────────────────────
def _load(path: str, label: str):
    if not os.path.exists(path):
        log.error("Model file not found: %s", path)
        raise FileNotFoundError(f"{label} not found at {path}. Set MODEL_DIR env var.")
    return joblib.load(path)

try:
    xgb_model = _load(XGB_PATH, "XGBoost model")
    rf_model  = _load(RF_PATH,  "RandomForest model")
    scaler    = _load(SCALER_PATH, "Scaler")
    log.info("✅ All models loaded successfully.")
except FileNotFoundError as exc:
    log.warning("⚠️  Running without models (%s). Predictions will be disabled.", exc)
    xgb_model = rf_model = scaler = None

# ── Load dataset ───────────────────────────────────────────────────────────────
try:
    df = pd.read_csv(DATASET_PATH)
    log.info("✅ Dataset loaded — %d rows.", len(df))
except FileNotFoundError:
    log.warning("⚠️  Dataset not found at %s. Hash/filename lookup disabled.", DATASET_PATH)
    df = pd.DataFrame()

# ── Feature definitions ────────────────────────────────────────────────────────
IDENTIFIER_COLS = ["md5Hash", "FileName"]
NUMERIC_FEATURES = [
    "Machine", "DebugSize", "DebugRVA", "MajorImageVersion",
    "MajorOSVersion", "ExportRVA", "ExportSize", "IatVRA",
    "MajorLinkerVersion", "MinorLinkerVersion", "NumberOfSections",
    "SizeOfStackReserve", "DllCharacteristics", "ResourceSize",
    "BitcoinAddresses",
]
ALL_FEATURES = IDENTIFIER_COLS + NUMERIC_FEATURES

# PE header → feature mapping (used for uploaded files)
PE_FEATURE_MAP = {
    "NumberOfSections":  lambda pe: len(pe.sections),
    "Machine":           lambda pe: pe.FILE_HEADER.Machine,
    "MajorLinkerVersion": lambda pe: pe.OPTIONAL_HEADER.MajorLinkerVersion,
    "MinorLinkerVersion": lambda pe: pe.OPTIONAL_HEADER.MinorLinkerVersion,
    "MajorImageVersion": lambda pe: pe.OPTIONAL_HEADER.MajorImageVersion,
    "MajorOSVersion":    lambda pe: pe.OPTIONAL_HEADER.MajorOperatingSystemVersion,
    "DllCharacteristics": lambda pe: pe.OPTIONAL_HEADER.DllCharacteristics,
    "SizeOfStackReserve": lambda pe: pe.OPTIONAL_HEADER.SizeOfStackReserve,
    "ExportRVA":  lambda pe: pe.OPTIONAL_HEADER.DataDirectory[0].VirtualAddress,
    "ExportSize": lambda pe: pe.OPTIONAL_HEADER.DataDirectory[0].Size,
    "IatVRA":     lambda pe: pe.OPTIONAL_HEADER.DataDirectory[12].VirtualAddress,
    "DebugRVA":   lambda pe: pe.OPTIONAL_HEADER.DataDirectory[6].VirtualAddress,
    "DebugSize":  lambda pe: pe.OPTIONAL_HEADER.DataDirectory[6].Size,
    "ResourceSize": lambda pe: pe.OPTIONAL_HEADER.DataDirectory[2].Size,
}

# ── Helper: extract PE features ────────────────────────────────────────────────
def extract_pe_features(data: bytes) -> dict:
    """Parse a PE binary and return a feature dict."""
    pe = pefile.PE(data=data)
    features = {}
    for name, getter in PE_FEATURE_MAP.items():
        try:
            features[name] = int(getter(pe))
        except Exception:
            features[name] = 0
    features["BitcoinAddresses"] = 0  # static analysis only; set 0 by default
    pe.close()
    return features

# ── Helper: run ensemble prediction ───────────────────────────────────────────
def run_prediction(feature_dict: dict) -> dict:
    """Scale features and return per-model + ensemble predictions with confidence."""
    if xgb_model is None or rf_model is None or scaler is None:
        raise RuntimeError("Models are not loaded. Check MODEL_DIR.")

    row = {f: feature_dict.get(f, 0) for f in NUMERIC_FEATURES}
    input_df = pd.DataFrame([row])

    # Scale
    input_scaled = pd.DataFrame(
        scaler.transform(input_df), columns=NUMERIC_FEATURES
    )

    # XGBoost
    xgb_pred  = int(xgb_model.predict(input_scaled)[0])
    xgb_proba = float(xgb_model.predict_proba(input_scaled)[0][1]) \
                if hasattr(xgb_model, "predict_proba") else float(xgb_pred)

    # RandomForest
    rf_pred  = int(rf_model.predict(input_scaled)[0])
    rf_proba = float(rf_model.predict_proba(input_scaled)[0][1]) \
               if hasattr(rf_model, "predict_proba") else float(rf_pred)

    # Ensemble — average probability, majority vote
    ensemble_proba = round((xgb_proba + rf_proba) / 2, 4)
    ensemble_pred  = 1 if ensemble_proba >= 0.5 else 0

    return {
        "xgboost":  {"label": "Ransomware" if xgb_pred  else "Benign", "confidence": round(xgb_proba  * 100, 2)},
        "rf":       {"label": "Ransomware" if rf_pred   else "Benign", "confidence": round(rf_proba   * 100, 2)},
        "ensemble": {"label": "Ransomware" if ensemble_pred else "Benign", "confidence": round(ensemble_proba * 100, 2)},
    }

# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Ransomware Detection API",
    description="Upload a PE file OR look up an md5Hash/FileName to detect ransomware.",
    version="7.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

# ── UI HTML ────────────────────────────────────────────────────────────────────
UI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>RansomGuard — Detection System</title>
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Syne:wght@400;700;800&display=swap" rel="stylesheet"/>
<style>
  :root {
    --bg:       #080b10;
    --surface:  #0d1117;
    --border:   #1e2d40;
    --accent:   #00e5ff;
    --danger:   #ff2d55;
    --safe:     #00ff88;
    --warn:     #ffcc00;
    --muted:    #4a5568;
    --text:     #cdd9e5;
    --mono:     'Share Tech Mono', monospace;
    --sans:     'Syne', sans-serif;
  }
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: var(--mono);
    min-height: 100vh;
    overflow-x: hidden;
  }

  /* Scanline overlay */
  body::before {
    content: '';
    position: fixed; inset: 0;
    background: repeating-linear-gradient(
      0deg, transparent, transparent 2px,
      rgba(0,229,255,0.015) 2px, rgba(0,229,255,0.015) 4px
    );
    pointer-events: none; z-index: 9999;
  }

  /* Grid background */
  .grid-bg {
    position: fixed; inset: 0; z-index: 0;
    background-image:
      linear-gradient(rgba(0,229,255,0.04) 1px, transparent 1px),
      linear-gradient(90deg, rgba(0,229,255,0.04) 1px, transparent 1px);
    background-size: 40px 40px;
  }

  .wrapper {
    position: relative; z-index: 1;
    max-width: 780px;
    margin: 0 auto;
    padding: 48px 24px 80px;
  }

  /* Header */
  header { margin-bottom: 48px; }
  .badge {
    display: inline-block;
    font-size: 11px; letter-spacing: 3px; text-transform: uppercase;
    color: var(--accent); border: 1px solid var(--accent);
    padding: 4px 12px; border-radius: 2px;
    margin-bottom: 16px;
    animation: pulse-border 2s ease-in-out infinite;
  }
  @keyframes pulse-border {
    0%,100% { box-shadow: 0 0 4px var(--accent); }
    50%      { box-shadow: 0 0 16px var(--accent); }
  }
  h1 {
    font-family: var(--sans);
    font-size: clamp(32px, 6vw, 56px);
    font-weight: 800;
    line-height: 1;
    color: #fff;
    margin-bottom: 12px;
  }
  h1 span { color: var(--accent); }
  .subtitle { font-size: 13px; color: var(--muted); letter-spacing: 1px; }

  /* Tabs */
  .tabs { display: flex; gap: 2px; margin-bottom: 32px; }
  .tab {
    flex: 1; padding: 10px;
    background: var(--surface); border: 1px solid var(--border);
    color: var(--muted); font-family: var(--mono); font-size: 12px;
    letter-spacing: 1px; text-transform: uppercase;
    cursor: pointer; transition: all .2s; text-align: center;
  }
  .tab.active, .tab:hover {
    background: rgba(0,229,255,0.08);
    border-color: var(--accent); color: var(--accent);
  }
  .tab-content { display: none; }
  .tab-content.active { display: block; }

  /* Card */
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 32px;
  }
  .card-label {
    font-size: 10px; letter-spacing: 3px;
    color: var(--muted); text-transform: uppercase;
    margin-bottom: 20px; display: flex; align-items: center; gap: 8px;
  }
  .card-label::after {
    content: ''; flex: 1; height: 1px; background: var(--border);
  }

  /* Form elements */
  .field { margin-bottom: 20px; }
  label { display: block; font-size: 11px; letter-spacing: 2px; color: var(--muted); margin-bottom: 8px; text-transform: uppercase; }
  input[type=text] {
    width: 100%; padding: 12px 16px;
    background: var(--bg); border: 1px solid var(--border);
    color: var(--text); font-family: var(--mono); font-size: 14px;
    border-radius: 2px; outline: none; transition: border-color .2s;
  }
  input[type=text]:focus { border-color: var(--accent); box-shadow: 0 0 0 2px rgba(0,229,255,0.1); }
  input[type=text]::placeholder { color: var(--muted); }

  /* Drop zone */
  .dropzone {
    border: 2px dashed var(--border);
    border-radius: 4px; padding: 48px 24px;
    text-align: center; cursor: pointer;
    transition: all .2s; position: relative;
  }
  .dropzone:hover, .dropzone.dragover {
    border-color: var(--accent);
    background: rgba(0,229,255,0.04);
  }
  .dropzone input { position: absolute; inset: 0; opacity: 0; cursor: pointer; width: 100%; }
  .dropzone-icon { font-size: 36px; margin-bottom: 12px; }
  .dropzone-text { font-size: 13px; color: var(--muted); }
  .dropzone-text strong { color: var(--accent); }
  .file-name { margin-top: 12px; font-size: 12px; color: var(--safe); min-height: 18px; }

  /* Buttons */
  .btn {
    display: block; width: 100%;
    padding: 14px; margin-top: 24px;
    background: transparent;
    border: 1px solid var(--accent); color: var(--accent);
    font-family: var(--mono); font-size: 13px; letter-spacing: 2px;
    text-transform: uppercase; cursor: pointer; border-radius: 2px;
    transition: all .2s; position: relative; overflow: hidden;
  }
  .btn::before {
    content: ''; position: absolute;
    top: 0; left: -100%; width: 100%; height: 100%;
    background: rgba(0,229,255,0.1);
    transition: left .3s ease;
  }
  .btn:hover::before { left: 0; }
  .btn:hover { box-shadow: 0 0 20px rgba(0,229,255,0.3); }
  .btn:disabled { opacity: .4; cursor: not-allowed; }

  /* Results */
  #results { margin-top: 32px; }
  .result-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 12px;
    margin-bottom: 12px;
  }
  .result-card {
    background: var(--bg); border: 1px solid var(--border);
    border-radius: 4px; padding: 16px 20px;
    transition: border-color .3s;
  }
  .result-card .model-name {
    font-size: 10px; letter-spacing: 2px; color: var(--muted);
    text-transform: uppercase; margin-bottom: 8px;
  }
  .result-card .verdict {
    font-family: var(--sans); font-size: 20px; font-weight: 700;
  }
  .result-card .confidence {
    font-size: 12px; color: var(--muted); margin-top: 4px;
  }
  .result-card.danger  { border-color: var(--danger); }
  .result-card.safe    { border-color: var(--safe);   }
  .result-card.danger .verdict { color: var(--danger); }
  .result-card.safe   .verdict { color: var(--safe);  }

  .ensemble-card {
    background: var(--bg); border: 1px solid var(--border);
    border-radius: 4px; padding: 20px 24px;
    display: flex; align-items: center; justify-content: space-between;
  }
  .ensemble-card .label { font-size: 11px; letter-spacing: 2px; color: var(--muted); text-transform: uppercase; }
  .ensemble-card .verdict {
    font-family: var(--sans); font-size: 28px; font-weight: 800;
  }
  .ensemble-card .conf-bar-wrap {
    width: 40%; background: var(--surface); border-radius: 2px; height: 6px; overflow: hidden;
  }
  .conf-bar { height: 100%; border-radius: 2px; transition: width .8s ease; }

  .ensemble-card.danger { border-color: var(--danger); }
  .ensemble-card.safe   { border-color: var(--safe);   }
  .ensemble-card.danger .verdict { color: var(--danger); }
  .ensemble-card.safe   .verdict { color: var(--safe);  }
  .ensemble-card.danger .conf-bar { background: var(--danger); }
  .ensemble-card.safe   .conf-bar { background: var(--safe); }

  /* Spinner */
  .spinner {
    display: none; text-align: center; padding: 32px;
    font-size: 12px; letter-spacing: 2px; color: var(--accent);
  }
  .spinner.active { display: block; }
  .spinner::after {
    content: ''; display: block; margin: 16px auto 0;
    width: 32px; height: 32px;
    border: 2px solid var(--border);
    border-top-color: var(--accent);
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  .error-box {
    background: rgba(255,45,85,.08);
    border: 1px solid var(--danger);
    color: var(--danger); border-radius: 4px;
    padding: 16px 20px; font-size: 13px; margin-top: 20px;
  }
  .reset-link {
    display: block; text-align: center; margin-top: 20px;
    font-size: 12px; letter-spacing: 2px; color: var(--muted);
    cursor: pointer; text-transform: uppercase;
    transition: color .2s;
  }
  .reset-link:hover { color: var(--accent); }
</style>
</head>
<body>
<div class="grid-bg"></div>
<div class="wrapper">
  <header>
    <div class="badge">⬡ RansomGuard v7</div>
    <h1>Threat<span>Scan</span></h1>
    <p class="subtitle">// ML-powered ransomware detection &mdash; XGBoost + RandomForest ensemble</p>
  </header>

  <div class="tabs">
    <button class="tab active" onclick="switchTab('lookup')">Hash / Filename Lookup</button>
    <button class="tab" onclick="switchTab('upload')">Upload PE File</button>
  </div>

  <!-- Tab: Lookup -->
  <div id="tab-lookup" class="tab-content active">
    <div class="card">
      <div class="card-label">Identifier</div>
      <div class="field">
        <label>md5Hash or FileName</label>
        <input type="text" id="lookup-input" placeholder="e.g. 4d1740b55f7e21f3f3b7b3da38c7c3a1"/>
      </div>
      <button class="btn" onclick="submitLookup()">▶ Analyse</button>
    </div>
  </div>

  <!-- Tab: Upload -->
  <div id="tab-upload" class="tab-content">
    <div class="card">
      <div class="card-label">PE Binary</div>
      <div class="dropzone" id="dropzone">
        <input type="file" id="file-input" accept=".exe,.dll,.sys" onchange="onFileChange(this)"/>
        <div class="dropzone-icon">⬆</div>
        <div class="dropzone-text"><strong>Click to browse</strong> or drag &amp; drop</div>
        <div class="dropzone-text" style="margin-top:6px">Accepts .exe · .dll · .sys</div>
        <div class="file-name" id="file-name"></div>
      </div>
      <button class="btn" id="upload-btn" onclick="submitUpload()" disabled>▶ Upload &amp; Analyse</button>
    </div>
  </div>

  <!-- Results area -->
  <div id="results"></div>
</div>

<script>
function switchTab(name) {
  document.querySelectorAll('.tab').forEach((t,i) => t.classList.toggle('active', ['lookup','upload'][i]===name));
  document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
  document.getElementById('tab-'+name).classList.add('active');
  document.getElementById('results').innerHTML = '';
}

function onFileChange(input) {
  const name = input.files[0]?.name || '';
  document.getElementById('file-name').textContent = name;
  document.getElementById('upload-btn').disabled = !name;
}

// Drag-and-drop
const dz = document.getElementById('dropzone');
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('dragover'); });
dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
dz.addEventListener('drop', e => {
  e.preventDefault(); dz.classList.remove('dragover');
  const dt = e.dataTransfer;
  if (dt.files.length) {
    document.getElementById('file-input').files = dt.files;
    onFileChange(document.getElementById('file-input'));
  }
});

function showSpinner() {
  document.getElementById('results').innerHTML =
    '<div class="spinner active">SCANNING</div>';
}

function renderResults(data) {
  const xgb = data.xgboost, rf = data.rf, ens = data.ensemble;
  const cls = v => v === 'Ransomware' ? 'danger' : 'safe';
  document.getElementById('results').innerHTML = `
    <div class="result-grid">
      <div class="result-card ${cls(xgb.label)}">
        <div class="model-name">XGBoost</div>
        <div class="verdict">${xgb.label}</div>
        <div class="confidence">${xgb.confidence}% confidence</div>
      </div>
      <div class="result-card ${cls(rf.label)}">
        <div class="model-name">RandomForest</div>
        <div class="verdict">${rf.label}</div>
        <div class="confidence">${rf.confidence}% confidence</div>
      </div>
    </div>
    <div class="ensemble-card ${cls(ens.label)}">
      <div>
        <div class="label">Ensemble Verdict</div>
        <div class="verdict">${ens.label}</div>
      </div>
      <div class="conf-bar-wrap">
        <div class="conf-bar" style="width:${ens.confidence}%"></div>
      </div>
      <div style="font-size:22px;font-family:var(--sans);font-weight:800">${ens.confidence}%</div>
    </div>
    <span class="reset-link" onclick="document.getElementById('results').innerHTML=''">✕ Clear results</span>
  `;
}

function showError(msg) {
  document.getElementById('results').innerHTML =
    `<div class="error-box">⚠ ${msg}</div>`;
}

async function submitLookup() {
  const id = document.getElementById('lookup-input').value.trim();
  if (!id) return;

  showSpinner();

  try {
    const fd = new FormData();
    fd.append('identifier', id);

    const res = await fetch('/api/predict', { method: 'POST', body: fd });

    const text = await res.text();   // ✅ read ONLY ONCE

    let data;
    try {
      data = JSON.parse(text);       // try parsing JSON
    } catch {
      throw new Error(text);         // fallback if plain text
    }

    if (!res.ok) {
      showError(data?.detail || data?.error || "Server error");
      return;
    }

    renderResults(data);

  } catch (e) {
    showError('Network error: ' + e.message);
  }
}

async function submitUpload() {
  const file = document.getElementById('file-input').files[0];
  if (!file) return;
  showSpinner();
  try {
    const fd = new FormData();
    fd.append('file', file);
    const res = await fetch('/api/upload', { method: 'POST', body: fd });
    const json = await res.json();
    if (!res.ok) { showError(json.detail || 'Unknown error'); return; }
    renderResults(json);
  } catch (e) { showError('Network error: ' + e.message); }
}
</script>
</body>
</html>"""

# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def home():
    return HTMLResponse(UI_HTML)


@app.post("/api/predict")
def api_predict(identifier: str = Form(...)):
    """Look up a file by md5Hash or FileName and return predictions."""
    if df.empty:
        raise HTTPException(503, "Dataset not loaded. Set DATASET_PATH env var.")

    identifier = identifier.strip()
    if not identifier:
        raise HTTPException(422, "identifier cannot be empty.")

    match = df[
        (df.get("md5Hash",  pd.Series(dtype=str)) == identifier) |
        (df.get("FileName", pd.Series(dtype=str)) == identifier)
    ]

    if match.empty:
        
        from fastapi.responses import JSONResponse
        return JSONResponse(
            status_code=404,
            content={"error": f"No record found for identifier: {identifier}"}

        )


    row = match.iloc[0]

    EXCLUDE_COLS = ["FileName", "md5Hash", "Machine"]
    feature_dict = {}
    for f in NUMERIC_FEATURES:
        if f in EXCLUDE_COLS:
            continue

        val = row.get(f, 0)

        if pd.isna(val):
            val = 0

        try:
            val = float(val)
        except:
            val = 0.0

        feature_dict[f] = val
    
    
    feature_dict = {}
    
    for f in NUMERIC_FEATURES:
        val = row.get(f, 0)
        
        if pd.isna(val):
            val = 0
            
        try:
            val = float(val)
        except:
            val = 0.0

        feature_dict[f] = val

    try:
        result = run_prediction(feature_dict)
    except RuntimeError as e:
        raise HTTPException(503, str(e))

    return JSONResponse(result)


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...)):
    """Upload a PE binary (.exe / .dll / .sys) and return predictions."""
    allowed_exts = {".exe", ".dll", ".sys"}
    ext = os.path.splitext(file.filename or "")[-1].lower()
    if ext not in allowed_exts:
        raise HTTPException(422, f"Unsupported file type '{ext}'. Allowed: {allowed_exts}")

    data = await file.read()
    if len(data) > 50 * 1024 * 1024:  # 50 MB cap
        raise HTTPException(413, "File too large (max 50 MB).")

    try:
        feature_dict = extract_pe_features(data)
    except pefile.PEFormatError as e:
        raise HTTPException(422, f"Not a valid PE file: {e}")
    except Exception as e:
        raise HTTPException(500, f"Feature extraction failed: {e}")

    # Compute MD5 for informational purposes
    md5 = hashlib.md5(data).hexdigest()

    try:
        result = run_prediction(feature_dict)
    except RuntimeError as e:
        raise HTTPException(503, str(e))

    return JSONResponse({"md5": md5, "filename": file.filename, **result})


# Backward-compatible HTML form endpoint (redirects to JSON API)
@app.post("/predict", response_class=HTMLResponse)
def predict_html(identifier: str = Form(...)):
    """Legacy HTML endpoint — now returns styled result via JavaScript fetch."""
    return HTMLResponse(UI_HTML)  # JS in UI_HTML calls /api/predict