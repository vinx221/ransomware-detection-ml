"""
Ransomware Process Monitor — v2.0
Improvements over v1:
  - Rich PE feature extraction (mirrors fastapi_app feature set)
  - Prediction confidence scores via predict_proba
  - Ensemble verdict (XGBoost + RandomForest average)
  - Process cache — skip already-scanned executables
  - Configurable via environment variables
  - Structured logging (JSON-friendly, coloured terminal output)
  - Threaded process scanning for speed
  - Graceful shutdown on Ctrl-C
  - Optional Windows toast notification on ransomware hit
"""

import os
import sys
import time
import hashlib
import logging
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import psutil
import pefile
import joblib
import numpy as np
import pandas as pd

# ── ANSI colours ───────────────────────────────────────────────────────────────
RED    = "\033[91m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("ransomguard")

# ── Config ─────────────────────────────────────────────────────────────────────
MODEL_DIR   = os.getenv("MODEL_DIR",   "ml_models")
XGB_PATH    = os.path.join(MODEL_DIR,  "xgb_ransomware_model.pkl")
RF_PATH     = os.path.join(MODEL_DIR,  "rf_ransomware_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR,  "scaler.pkl")

NUMERIC_FEATURES = [
    "Machine", "DebugSize", "DebugRVA", "MajorImageVersion",
    "MajorOSVersion", "ExportRVA", "ExportSize", "IatVRA",
    "MajorLinkerVersion", "MinorLinkerVersion", "NumberOfSections",
    "SizeOfStackReserve", "DllCharacteristics", "ResourceSize",
    "BitcoinAddresses",
]

PE_FEATURE_MAP = {
    "NumberOfSections":   lambda pe: len(pe.sections),
    "Machine":            lambda pe: pe.FILE_HEADER.Machine,
    "MajorLinkerVersion": lambda pe: pe.OPTIONAL_HEADER.MajorLinkerVersion,
    "MinorLinkerVersion": lambda pe: pe.OPTIONAL_HEADER.MinorLinkerVersion,
    "MajorImageVersion":  lambda pe: pe.OPTIONAL_HEADER.MajorImageVersion,
    "MajorOSVersion":     lambda pe: pe.OPTIONAL_HEADER.MajorOperatingSystemVersion,
    "DllCharacteristics": lambda pe: pe.OPTIONAL_HEADER.DllCharacteristics,
    "SizeOfStackReserve": lambda pe: pe.OPTIONAL_HEADER.SizeOfStackReserve,
    "ExportRVA":    lambda pe: pe.OPTIONAL_HEADER.DataDirectory[0].VirtualAddress,
    "ExportSize":   lambda pe: pe.OPTIONAL_HEADER.DataDirectory[0].Size,
    "IatVRA":       lambda pe: pe.OPTIONAL_HEADER.DataDirectory[12].VirtualAddress,
    "DebugRVA":     lambda pe: pe.OPTIONAL_HEADER.DataDirectory[6].VirtualAddress,
    "DebugSize":    lambda pe: pe.OPTIONAL_HEADER.DataDirectory[6].Size,
    "ResourceSize": lambda pe: pe.OPTIONAL_HEADER.DataDirectory[2].Size,
}

# ── Load models ────────────────────────────────────────────────────────────────
def load_models():
    errors = []
    for path, label in [(XGB_PATH, "XGBoost"), (RF_PATH, "RandomForest"), (SCALER_PATH, "Scaler")]:
        if not os.path.exists(path):
            errors.append(f"{label} not found: {path}")
    if errors:
        for e in errors:
            log.error("%s❌ %s%s", RED, e, RESET)
        log.error("Set the MODEL_DIR environment variable to your model directory.")
        sys.exit(1)

    return joblib.load(XGB_PATH), joblib.load(RF_PATH), joblib.load(SCALER_PATH)


xgb_model, rf_model, scaler = load_models()
log.info("%s✅ Models loaded from %s%s", GREEN, MODEL_DIR, RESET)

# ── Scanned-path cache (thread-safe) ──────────────────────────────────────────
_cache_lock = threading.Lock()
_scanned: dict[str, dict] = {}   # exe_path → last result


# ── Feature extraction ─────────────────────────────────────────────────────────
def extract_features(file_path: str) -> Optional[dict]:
    """Parse a PE binary on disk and return feature dict."""
    try:
        pe = pefile.PE(file_path, fast_load=True)
        features: dict[str, int] = {}
        for name, getter in PE_FEATURE_MAP.items():
            try:
                features[name] = int(getter(pe))
            except Exception:
                features[name] = 0
        features["BitcoinAddresses"] = 0
        pe.close()
        return features
    except pefile.PEFormatError:
        return None          # Not a PE file — skip silently
    except PermissionError:
        return None          # Can't read — skip silently
    except Exception as exc:
        log.debug("Feature extraction error for %s: %s", file_path, exc)
        return None


# ── Prediction ─────────────────────────────────────────────────────────────────
def predict(features: dict) -> dict:
    """Return per-model and ensemble predictions with confidence %."""
    row = {f: features.get(f, 0) for f in NUMERIC_FEATURES}
    df_input = pd.DataFrame([row])
    df_scaled = pd.DataFrame(scaler.transform(df_input), columns=NUMERIC_FEATURES)

    xgb_pred  = int(xgb_model.predict(df_scaled)[0])
    xgb_conf  = float(xgb_model.predict_proba(df_scaled)[0][1]) \
                if hasattr(xgb_model, "predict_proba") else float(xgb_pred)

    rf_pred   = int(rf_model.predict(df_scaled)[0])
    rf_conf   = float(rf_model.predict_proba(df_scaled)[0][1]) \
                if hasattr(rf_model, "predict_proba") else float(rf_pred)

    ens_conf  = (xgb_conf + rf_conf) / 2
    ens_pred  = 1 if ens_conf >= 0.5 else 0

    return {
        "xgboost":  {"label": "Ransomware" if xgb_pred else "Benign", "confidence": round(xgb_conf * 100, 1)},
        "rf":       {"label": "Ransomware" if rf_pred  else "Benign", "confidence": round(rf_conf  * 100, 1)},
        "ensemble": {"label": "Ransomware" if ens_pred else "Benign", "confidence": round(ens_conf * 100, 1)},
    }


# ── Desktop notification (optional, Windows only) ──────────────────────────────
def _notify(title: str, msg: str):
    try:
        from plyer import notification
        notification.notify(title=title, message=msg, timeout=8)
    except Exception:
        pass   # plyer not installed or not supported — silently skip


# ── Single file scan ───────────────────────────────────────────────────────────
def scan_file(file_path: str, verbose: bool = True) -> Optional[dict]:
    """Scan one file; return prediction dict or None on failure."""
    file_path = os.path.abspath(file_path)

    if not os.path.isfile(file_path):
        log.error("%s❌ File not found: %s%s", RED, file_path, RESET)
        return None

    log.info("%s📂 Scanning: %s%s", CYAN, file_path, RESET)
    features = extract_features(file_path)

    if features is None:
        log.error("%s❌ Could not parse PE headers from %s%s", RED, file_path, RESET)
        return None

    result = predict(features)
    ens = result["ensemble"]
    xgb = result["xgboost"]
    rf  = result["rf"]
    is_threat = ens["label"] == "Ransomware"

    colour = RED if is_threat else GREEN
    icon   = "🚨" if is_threat else "✅"

    print(f"\n{'─'*60}")
    print(f"  {BOLD}File:{RESET}     {os.path.basename(file_path)}")
    print(f"  {BOLD}MD5:{RESET}      {hashlib.md5(open(file_path,'rb').read()).hexdigest()}")
    print(f"  {BOLD}XGBoost:{RESET}  {xgb['label']}  ({xgb['confidence']}%)")
    print(f"  {BOLD}RF:{RESET}       {rf['label']}  ({rf['confidence']}%)")
    print(f"  {colour}{BOLD}{icon} Ensemble: {ens['label']}  ({ens['confidence']}% confidence){RESET}")
    print(f"{'─'*60}\n")

    if is_threat:
        _notify("🚨 RansomGuard Alert", f"Threat detected: {os.path.basename(file_path)}")

    return result


# ── Process monitor ────────────────────────────────────────────────────────────
def _scan_process(proc_info: dict, notify: bool) -> None:
    """Worker: scan a single process executable."""
    exe_path = proc_info.get("exe")
    if not exe_path or not os.path.isfile(exe_path):
        return

    with _cache_lock:
        if exe_path in _scanned:
            return     # already evaluated this binary
        _scanned[exe_path] = {}   # reserve slot

    features = extract_features(exe_path)
    if features is None:
        with _cache_lock:
            del _scanned[exe_path]
        return

    result = predict(features)
    ens = result["ensemble"]
    is_threat = ens["label"] == "Ransomware"

    with _cache_lock:
        _scanned[exe_path] = result

    pid  = proc_info.get("pid", "?")
    name = proc_info.get("name", "?")
    conf = ens["confidence"]

    if is_threat:
        log.warning(
            "%s🚨 THREAT  pid=%-6s  conf=%-5.1f%%  name=%s  path=%s%s",
            RED, pid, conf, name, exe_path, RESET,
        )
        if notify:
            _notify("🚨 RansomGuard", f"Threat: {name} (PID {pid}) — {conf:.1f}% confidence")
    else:
        log.info(
            "%s✅ Safe    pid=%-6s  conf=%-5.1f%%  name=%s%s",
            GREEN, pid, conf, name, RESET,
        )


def monitor_processes(interval: int = 5, workers: int = 8, notify: bool = True):
    """
    Continuously scan running processes.

    Args:
        interval: Seconds between full process sweeps.
        workers:  Thread pool size for parallel scanning.
        notify:   Show desktop notification on threat detection.
    """
    log.info("%s🔍 RansomGuard monitor started  (interval=%ds, workers=%d)%s",
             CYAN, interval, workers, RESET)
    log.info("Press Ctrl-C to stop.\n")

    try:
        while True:
            procs = []
            for proc in psutil.process_iter(attrs=["pid", "name", "exe"]):
                try:
                    procs.append(proc.info)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue

            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(_scan_process, p, notify): p for p in procs}
                for _ in as_completed(futures):
                    pass   # results logged inside worker

            threats = sum(
                1 for v in _scanned.values()
                if v.get("ensemble", {}).get("label") == "Ransomware"
            )
            log.info(
                "%s── sweep complete  scanned=%d  threats=%d  cache=%d%s",
                YELLOW, len(procs), threats, len(_scanned), RESET,
            )
            time.sleep(interval)

    except KeyboardInterrupt:
        log.info("\n%s🛑 Monitor stopped by user.%s", YELLOW, RESET)


# ── Entry point ────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="RansomGuard — ML-based ransomware detector",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # scan subcommand
    scan_p = subparsers.add_parser("scan", help="Scan a specific file")
    scan_p.add_argument("file", help="Path to the PE file (.exe / .dll / .sys)")

    # monitor subcommand
    mon_p = subparsers.add_parser("monitor", help="Monitor running processes in real-time")
    mon_p.add_argument("--interval", type=int, default=5,
                       help="Seconds between sweeps (default: 5)")
    mon_p.add_argument("--workers",  type=int, default=8,
                       help="Parallel scanning threads (default: 8)")
    mon_p.add_argument("--no-notify", action="store_true",
                       help="Disable desktop notifications")

    args = parser.parse_args()

    if args.command == "scan":
        result = scan_file(args.file)
        sys.exit(0 if result else 1)

    elif args.command == "monitor":
        monitor_processes(
            interval=args.interval,
            workers=args.workers,
            notify=not args.no_notify,
        )


if __name__ == "__main__":
    main()