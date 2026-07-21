# exam-ml — SECT Exam Anomaly Detection Service

A Flask-based machine learning microservice that detects potential academic dishonesty during online exams by analyzing student behavior logs (tab switching, copy/paste, response timing, and keystroke rhythm). This service is the ML backend for **SECT** (thesis project), consumed by a Laravel web application over HTTP.

The system does not make a final accusation — it computes a **Cheating Probability Index (CPI)**, a weighted composite score from four independent anomaly-detection models, and returns it to the host application for a human proctor/instructor to review.

---

## Table of Contents

1. [System Architecture](#system-architecture)
2. [Detection Models](#detection-models)
3. [Cheating Probability Index (CPI)](#cheating-probability-index-cpi)
4. [Project Structure](#project-structure)
5. [API Reference](#api-reference)
6. [Database Schema (Expected)](#database-schema-expected)
7. [Setup & Installation](#setup--installation)
8. [Running the Service](#running-the-service)
9. [Model Training & Evaluation](#model-training--evaluation)
10. [Configuration](#configuration)
11. [Tech Stack](#tech-stack)
12. [Known Limitations](#known-limitations)

---

## System Architecture

The pipeline that runs on every `/process-exam` request follows nine sequential stages:

```
Raw behavior logs (MySQL, 4 tables)
        │
        ▼
1. Load & merge  ──────────────  db.py
2. Clean          ─────────────  cleaning.py
3. Validate       ─────────────  validation.py
4. Feature extraction ─────────  features.py
5. Load trained models (.pkl)
6. Normalize + score (4 models) ─ models_ml.py
7. Compute CPI    ─────────────  cpi.py
8. Build results list
9. Persist to MySQL ───────────  db.py
        │
        ▼
JSON response → Laravel backend
```

Each student's raw event stream (keystrokes, tab switches, copy/paste, question open/submit timestamps) is reduced to a single feature row, scored independently by four models, and combined into one interpretable percentage score.

---

## Detection Models

Four independent, purpose-built models are trained on separate feature subsets — each targets a different cheating behavior so that a weakness in one model does not compromise the whole system.

| # | Model | Behavior Detected | Features Used | Type |
|---|-------|-------------------|----------------|------|
| 1 | Isolation Forest (Tab) | Leaving the exam tab (e.g., to search answers) | `tab_switch_count`, `avg_duration_away`, `max_duration_away` | Unsupervised, tree-based |
| 2 | Isolation Forest (RT) | Abnormally fast/slow question response time | `avg_rt`, `min_rt`, `max_rt`, `std_rt` | Unsupervised, tree-based |
| 3 | One-Class SVM | Copy, paste, cut, and keyboard shortcut usage | `copy_count`, `paste_count`, `cut_count`, `shortcut_count` | Unsupervised, kernel-based (RBF) |
| 4 | Gaussian HMM | Deviation from a student's own keystroke rhythm (keystroke dynamics / biometrics) | Inter-Keystroke Interval (IKI) sequence, per-student baseline | Unsupervised, sequential/generative |

**Isolation Forest** (`sklearn.ensemble.IsolationForest`, `n_estimators=200`, `contamination=0.05`) isolates outliers by randomly partitioning feature space — anomalous points require fewer splits to isolate. Two separate instances are trained: one for tab-switching behavior, one for response-time behavior.

**One-Class SVM** (`sklearn.svm.OneClassSVM`, `kernel='rbf'`, `nu=0.02`, fixed `gamma=1.0`) learns a decision boundary around normal copy/paste behavior (which, in a legitimate exam, is almost always zero). `gamma='scale'` was deliberately avoided because near-zero feature variance in the training data produces a degenerate boundary; a fixed gamma keeps the boundary stable.

**Gaussian HMM** (`hmmlearn.hmm.GaussianHMM`, `n_components=3`, `covariance_type='diag'`) is trained **per student** on a pre-exam typing baseline (minimum 50 keystroke intervals, submitted via `/train-baseline`). During the exam, the student's live keystroke rhythm is scored against their own saved model — this is the only one of the four models that is personalized rather than population-trained. Two drift signals are combined and the larger one is used:
- **Log-likelihood drop**: how well the exam typing fits the baseline HMM.
- **Ratio shift**: how much the average typing speed changed from baseline.

The three population-level models (Isolation Forest ×2, One-Class SVM) are trained once offline via `train_models.py` on synthetic data and reused for every exam thereafter (`.pkl` files loaded at request time). The HMM is trained live, once per student, when they complete a typing calibration test.

---

## Cheating Probability Index (CPI)

Rather than flagging a student the moment any single model fires (which produces high false-positive rates), the four raw model outputs are normalized to a common `[0, 1]` scale and combined into one weighted score (`cpi.py`).

### Weights (sum = 1.0)

| Signal | Weight | Rationale |
|---|---|---|
| One-Class SVM (copy/paste) | **0.40** | Direct, deliberate action — strongest signal |
| Isolation Forest (tab switching) | **0.30** | Behavioral but has innocent explanations |
| Isolation Forest (response time) | **0.15** | Meaningful but ambiguous (fast ≠ cheating) |
| HMM (keystroke rhythm) | **0.15** | Requires baseline data; weighted lower for data-dependency |

### Normalization per model

Because each model's raw `decision_function` output has different scale properties, each is normalized differently before weighting:

- **One-Class SVM** → sigmoid inversion, rescaled so the decision boundary maps to `0.0` (`_sigmoid_norm`). Handles the model's unbounded decision-function magnitude.
- **Isolation Forest (RT)** → linear mapping from the empirical range `[-0.5, 0.0]` to `[1.0, 0.0]` (`_iso_norm`), since Isolation Forest's `decision_function` is bounded in a narrow range regardless of anomaly severity (a documented property of the algorithm).
- **Isolation Forest (Tab)** → severity graded directly from raw feature exceedances above the learned "normal" ceiling (0–3 switches, ≤3s duration), rather than from `decision_function`, since binary detection alone loses magnitude information (`_iso_tab_severity`).
- **HMM** → the combined drift signal, clipped to `[0, 2]` and rescaled to `[0, 1]` (`_hmm_norm`).

### Formula

```
CPI_raw = (0.40 × svm_norm) + (0.30 × tab_norm) + (0.15 × rt_norm) + (0.15 × hmm_norm)
CPI_score (%) = CPI_raw × 100
```

### Thresholds (quartile-based)

| CPI Score | Label | `is_flagged` |
|---|---|---|
| 0–24% | Unlikely | `False` |
| 25–49% | Possible | `False` |
| 50–74% | Likely | `True` |
| 75–100% | Highly Likely | `True` |

A student is only surfaced to the instructor as flagged when the **combined weighted score** crosses 50%, not when any single model fires in isolation. All four raw scores and per-algorithm flags are still returned alongside the CPI for transparency and manual review.

---

## Project Structure

```
exam-ml/
├── app.py                # Flask entry point — HTTP routes and pipeline orchestration
├── db.py                 # MySQL I/O — loads raw logs, saves results; mock-data mode for local dev
├── cleaning.py            # Row-level data cleaning (type coercion, dedup, dropna)
├── validation.py          # Row-level validation (exam time window, email/ID/action-type checks)
├── features.py             # Per-student feature extraction + MinMax normalization
├── models_ml.py            # Model definitions: train/score functions for all 4 algorithms
├── cpi.py                  # Cheating Probability Index — normalization, weighting, thresholds
├── constants.py             # All tunable constants: feature lists, CPI weights/thresholds, paths
├── synthetic_data.py        # Synthetic data generators for training and evaluation
├── train_models.py          # One-time offline training script for the 3 population-level models
├── evaluate_models.py        # Accuracy evaluation harness against a labeled synthetic test set
├── test.http                 # Manual HTTP request examples (health check, process-exam)
├── requirements.txt           # Pinned Python dependencies
├── deploy.sh                  # Deployment script placeholder
├── .python-version              # Python 3.11.9 (pyenv)
└── .gitignore
```

### File responsibilities in detail

| File | Responsibility |
|---|---|
| `app.py` | Defines three routes: `/health`, `/train-baseline`, `/process-exam`. Owns the end-to-end orchestration of the 9-stage pipeline described above, including UTC datetime parsing (`_parse_utc`) for the exam time window. |
| `db.py` | Abstracts all database access. `get_logs_for_session()` reads and reconstructs a unified event log from four separate MySQL tables (`tab_switch_logs`, `keyboard_shortcut_logs`, `keystroke_dynamics_logs`, `response_time_logs`). `save_results_to_db()` upserts results into `exam_results`. Includes a `USE_MOCK_DATA` toggle and `_generate_mock_logs()` for running the pipeline without a live database. |
| `cleaning.py` | Type-coerces timestamps/IDs/strings, removes duplicate events, drops rows with missing required fields, sorts chronologically per student. |
| `validation.py` | Filters events outside the reported exam window, removes out-of-order (negative time-delta) events, and validates email format, student ID format, and action-type whitelist using `email_validator` and regex from `constants.py`. |
| `features.py` | Converts a cleaned/validated event log into one feature row per student: tab-switch duration stats, copy/paste/shortcut counts, question response-time stats, and keystroke inter-key-interval (IKI) mean/std/sequence. Also owns `MinMaxScaler` fit/load logic for any features that require scaling (currently none, by design — see `SCALE_FEATURES` in `constants.py`). |
| `models_ml.py` | Train/score function pairs for all four models: `train_isolation_forest_tab/score_isolation_forest_tab`, `train_isolation_forest_rt/score_isolation_forest_rt`, `train_oc_svm/score_oc_svm`, and `train_student_hmm/score_hmm`. Persists trained models to disk with `joblib`. |
| `cpi.py` | Normalizes each model's raw score, applies the weighted CPI formula, assigns a quartile-based label, and determines the final `is_flagged` boolean. |
| `constants.py` | Single source of truth for valid action types, feature-column lists per model, IKI outlier bounds, model file paths, and all CPI weights/thresholds (each with a literature reference in comments). |
| `synthetic_data.py` | `generate_training_data()` produces unlabeled "normal-only" synthetic students for training the three population-level models. `generate_test_data()` produces a labeled mix of normal / clearly-suspicious / borderline-suspicious synthetic students for accuracy evaluation. |
| `train_models.py` | One-time script: generates synthetic training data, fits the scaler, and trains + saves Isolation Forest (Tab), Isolation Forest (RT), and One-Class SVM to `models/`. Must be run before the Flask service can score any exam (HMM models are trained separately, per-student, in production). |
| `evaluate_models.py` | Generates a labeled synthetic test set (1,000 normal + 1,000 suspicious) and reports per-model accuracy plus an averaged accuracy across all four models, including a temporary/self-cleaning HMM evaluation pass. |
| `test.http` | Example REST Client requests (VS Code REST Client / JetBrains HTTP Client format) for manually hitting `/health` and `/process-exam` during development. |
| `requirements.txt` | Exact pinned versions of all Python dependencies (Flask, scikit-learn, hmmlearn, pandas, numpy, mysql-connector-python, python-dotenv, email-validator, etc.). |
| `deploy.sh` | Reserved for deployment automation (currently a placeholder). |
| `.python-version` | Pins the interpreter to Python 3.11.9 for `pyenv`. |
| `.gitignore` | Excludes virtual environments, trained `.pkl` model artifacts (regenerated per environment), `__pycache__`, `.env`, and editor/OS files from version control. |

---

## API Reference

All endpoints return JSON. Base URL in development: `http://127.0.0.1:5001`.

### `GET /health`
Liveness check.

**Response `200`**
```json
{ "status": "ok" }
```

### `POST /train-baseline`
Called once per student after they complete a pre-exam typing calibration test. Trains and saves a personal Gaussian HMM used later by `/process-exam` to detect keystroke-rhythm drift.

**Request body**
```json
{
  "student_id": "42",
  "flight_times_ms": [112.5, 98.0, 145.2, "... minimum 50 values"]
}
```

**Responses**
- `200` — `{ "student_id": "42", "iki_count": 120, "status": "trained" }`
- `400` — missing fields or fewer than 50 keystroke intervals provided
- `500` — unexpected server error

### `POST /process-exam`
Called by the Laravel backend when an exam submission ends. Runs the full 9-stage pipeline and returns a CPI-scored result per student, and persists the results to `exam_results`.

**Request body**
```json
{
  "session_id": "1",
  "exam_start": "2026-03-23T03:35:02Z",
  "exam_end":   "2026-03-23T03:43:09Z"
}
```
> `exam_start`/`exam_end` must always be UTC ISO-8601 (`Z` suffix). If omitted, the service falls back to an unrestricted time window (year 2000–2100).

**Response `200`**
```json
{
  "session_id": "1",
  "students_processed": 5,
  "students_flagged": 1,
  "results": [
    {
      "student_id": "4",
      "is_flagged": true,
      "cpi_score": 62.4,
      "cpi_label": "Likely",
      "iso_tab_flagged": true,
      "rt_flagged": false,
      "svm_flagged": true,
      "hmm_flagged": false,
      "iso_tab_score": -0.31,
      "rt_score": -0.08,
      "svm_score": -2.14,
      "hmm_score": 0.42
    }
  ]
}
```

**Error responses**
- `400` — `session_id` missing
- `500` — trained models not found on disk (`train_models.py` has not been run), or an unhandled server error (stack trace logged server-side)

---

## Database Schema (Expected)

`db.py` reads from and writes to a MySQL database (default name `sect_app`) owned by the Laravel application. The service expects the following tables to exist:

| Table | Purpose |
|---|---|
| `exam_submissions` | Maps `submission_id` → `exam_id`, `student_id` |
| `users` | Provides student `email` by `student_id` |
| `tab_switch_logs` | `is_return_event`, `hidden_duration_ms`, `occurred_at` per submission |
| `keyboard_shortcut_logs` | `keys`, `is_paste`, `question_id`, `occurred_at` per submission |
| `keystroke_dynamics_logs` | `question_id`, `flight_times_ms` (JSON array), `occurred_at`, `is_baseline` flag |
| `response_time_logs` | `question_id`, `response_time_ms`, `occurred_at`, `is_baseline` flag |
| `exam_results` | Write target — stores CPI score/label, `is_flagged`, and all four per-algorithm scores/flags, upserted on `(submission_id, student_id)` |

> **Note on timestamps:** MySQL `TIMESTAMP` columns are stored in UTC. If viewing raw data in phpMyAdmin (which displays in Philippine time, UTC+8), subtract 8 hours before using a value as `exam_start`/`exam_end` in a request.

---

## Setup & Installation

### Prerequisites
- Python **3.11.9** (see `.python-version`)
- A MySQL database matching the schema above (or `USE_MOCK_DATA = True` in `db.py` for local development without a database)

### Steps

```bash
# 1. Clone and enter the project
git clone <repo-url>
cd exam-ml

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables (create a .env file)
DB_HOST=localhost
DB_USER=root
DB_PASSWORD=
DB_NAME=sect_app
```

`.env` is read by `python-dotenv` in `db.py` and is excluded from version control via `.gitignore`.

---

## Running the Service

```bash
# 1. Train the three population-level models (must run once before first use)
python train_models.py

# 2. Start the Flask server
python app.py
# Service listens on http://127.0.0.1:5001
```

Manual endpoint testing is available via `test.http` (compatible with the VS Code REST Client extension or JetBrains HTTP Client).

---

## Model Training & Evaluation

```bash
# Train Isolation Forest (Tab), Isolation Forest (RT), and One-Class SVM
# on synthetic "normal student" data, and fit the feature scaler.
python train_models.py

# Evaluate accuracy of all four models against a labeled synthetic
# test set (1,000 normal + 1,000 suspicious students).
python evaluate_models.py
```

`evaluate_models.py` reports per-model accuracy plus an averaged score across all four algorithms. Because both training and evaluation currently rely on synthetic data (`synthetic_data.py`) rather than real exam logs, reported accuracy is an internal sanity check on the modeling approach, not a measurement of real-world detection performance.

Trained model artifacts (`models/*.pkl`, `models/hmm/*.pkl`) are intentionally excluded from version control (see `.gitignore`) and must be regenerated (or restored per-student for the HMM) in each deployment environment.

---

## Configuration

All tunable parameters live in `constants.py`:

- **Valid action types & their encoding** (`VALID_ACTION_TYPES`, `ACTION_TYPE_MAP`)
- **Student ID validation pattern** (`STUDENT_ID_REGEX`)
- **Keystroke interval bounds** used to filter outlier IKIs (`IKI_MIN_MS`, `IKI_MAX_MS`)
- **Model file paths and per-model feature lists** (`ISO_TAB_PATH`/`ISO_TAB_FEATURES`, `ISO_RT_PATH`/`ISO_RT_FEATURES`, `OC_SVM_PATH`/`OC_SVM_FEATURES`, `SCALER_PATH`)
- **CPI weights** (`CPI_WEIGHT_SVM`, `CPI_WEIGHT_ISO_TAB`, `CPI_WEIGHT_ISO_RT`, `CPI_WEIGHT_HMM`)
- **CPI thresholds** (`CPI_THRESHOLD_POSSIBLE`, `CPI_THRESHOLD_LIKELY`, `CPI_THRESHOLD_HIGHLY_LIKELY`)

Each weight and threshold is documented in-line with its supporting literature reference (e.g., Chandola et al. 2009; Liu et al. 2008; Corrigan-Gibbs et al. 2015; Wollack & Fremer 2013).

---

## Tech Stack

| Layer | Technology |
|---|---|
| Web framework | Flask 3.1 |
| ML / anomaly detection | scikit-learn 1.8 (`IsolationForest`, `OneClassSVM`), hmmlearn 0.3 (`GaussianHMM`) |
| Data processing | pandas 3.0, NumPy 2.4 |
| Model persistence | joblib |
| Database | MySQL via `mysql-connector-python` |
| Validation | `email-validator`, regex |
| Config | `python-dotenv` |
| Language runtime | Python 3.11.9 |

---

## Known Limitations

- **Population-level models are trained on synthetic data**, not real exam logs, since real labeled cheating data is not available for a thesis project. Reported evaluation accuracy reflects internal consistency of the modeling approach rather than real-world performance.
- **The HMM model requires a clean pre-exam typing baseline** (minimum 50 keystrokes) per student; students without a baseline are silently skipped for that signal (contributes 0 to CPI) rather than blocking the pipeline.
- **CPI weights and thresholds are literature-informed defaults**, not empirically tuned against a validated real-world dataset, and are intended to be revisited as real usage data becomes available.
- `deploy.sh` is currently a placeholder and does not yet contain deployment automation.
