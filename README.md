# Ransomware Detection Using ML

An end-to-end machine learning system for detecting ransomware using static Portable Executable (PE) header features, an ensemble of **Random Forest** and **XGBoost**, a **FastAPI** web interface, and a continuous **psutil + pefile** process monitor.

## Overview

Traditional signature-based antivirus tools struggle against polymorphic, packed, and zero-day ransomware variants. This project analyzes static structural and statistical attributes of Windows executables (`.exe` / `.dll`)—such as section counts, section entropy, `DllCharacteristics`, `SizeOfStackReserve`, entry points, and import/export metadata—without executing the binary.

Key highlights from evaluation:
* **Dataset:** ~100,000 samples split 80% for training and 20% for validation.
* **Ensemble Models:** Parallel evaluation with **Random Forest** (`max_features='sqrt'`) and **XGBoost** (`n_estimators=500`, `learning_rate=0.05`, `max_depth=6`, `gamma=0.1`), achieving 98.4% F1-score correlation across the models and tuned to favor recall.
* **Real-Time Process Daemon:** `monitor.py` inspects active PIDs every 5 seconds with an average detection/hook latency of ~45 ms and under 3% CPU overhead on tested setups.

## Architecture & Components

* **Model Training & EDA (`ransomeware.ipynb`, `ransomware_detection_latest.ipynb`, `Untitled2.ipynb`):** Exploratory data analysis (such as section counts and section entropy distributions), `StandardScaler` normalization, and training/serialization (`joblib`) of `rf_ransomware_model.pkl`, `xgb_ransomware_model.pkl`, and `scaler.pkl`.
* **FastAPI Web Service (`fastapi_app.py`):** Serves a dark-mode web UI and RESTful endpoints (`/predict` for MD5 hash or filename lookups and `/upload` for binary file analysis), rendering status alerts via Jinja2 templates.
* **Background Process Monitor (`monitor.py` & `monitor.spec`):** Iterates over running processes via `psutil`, parses executable paths via `pefile`, scales features, and runs inference.
* **Dataset Archive (`data_file.csv.zip`):** Compressed dataset archive included in the repository.

## Setup & Usage

1. **Clone the repository and install dependencies:**
   ```bash
   git clone [https://github.com/vinx221/ransomware-detection-ml.git](https://github.com/vinx221/ransomware-detection-ml.git)
   cd ransomware-detection-ml
   pip install fastapi uvicorn jinja2 python-multipart joblib pandas numpy scikit-learn xgboost psutil pefile