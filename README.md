# Time-Series Anomaly Detection & Analytics Dashboard

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![statsmodels](https://img.shields.io/badge/statsmodels-STL-0A6EBD)](https://www.statsmodels.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/)

Unsupervised detection of unusual daily cloud spend on a synthetic time series, with a reproducible Python pipeline and a Streamlit evaluation dashboard.

The team compares **STL residual thresholding**, **global Z-score**, and **Isolation Forest** on the same 486-day series using **precision, recall, and F1-score**. The project performs retrospective detection on a static dataset. It does **not** forecast future costs.

---

## Table of contents

- [Project Overview](#project-overview)
- [System Architecture](#system-architecture)
- [Comparative Benchmark Results](#comparative-benchmark-results)
- [Interactive Dashboard](#interactive-dashboard)
- [Engineering Team](#engineering-team)
- [Dataset and Processing](#dataset-and-processing)
- [Detection Methods](#detection-methods)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Installation and Usage](#installation-and-usage)
- [Applications and Competencies](#applications-and-competencies)
- [Limitations and Future Work](#limitations-and-future-work)

---

## Project Overview

Unusual cloud bills are easy to miss when spend already moves with trend and a weekday/weekend cycle. A Saturday that is expensive *for a Saturday* can still look ordinary next to a typical Tuesday. A detector that only watches the global mean will miss that case or, if it is too sensitive, flag normal low-spend days.

This repository is a **collaborative academic project** by three students at **Konya Food and Agriculture University**. The team built an end-to-end pipeline that:

1. Generates a reproducible daily cost series for a single service (`AmazonEC2`), with trend, weekly seasonality, and Gaussian noise.
2. Injects **six labelled anomalies**, including one smaller **contextual** weekend spike.
3. Runs three unsupervised detectors that never see the labels at fit time.
4. Scores each detector against the injected labels with scikit-learn.
5. Presents the comparison in Streamlit and Plotly so a reader can switch models and inspect which days were caught or missed.

| For | What this project shows |
| --- | --- |
| Software engineering | Modular Python stages, CSV contracts between scripts, Streamlit + Plotly UI |
| Data analytics / data science | Time-series decomposition, statistical outliers, unsupervised ML, metric-based comparison |
| IT consulting / business analysis | Cost-anomaly framing, precision vs recall trade-offs, stakeholder-facing presentation of findings |

This GitHub copy is a public portfolio fork of the original team repository ([ONLYPREVIEW/Anomaly-Detection](https://github.com/ONLYPREVIEW/Anomaly-Detection)). See [Engineering Team](#engineering-team) for team members and individual contributions.

---

## System Architecture

The system is a **batch pipeline**. Scripts communicate through CSV files. There is no database, API, scheduler, or live billing feed.

```mermaid
flowchart TB
    subgraph gen ["Data generation"]
        DG["Src/data_generator.py"]
        DG --> SYN["Data/synthetic_cur_data.csv<br/>486 days, 6 injected labels"]
    end

    subgraph det ["Unsupervised detection"]
        SYN --> AD["Src/anomaly_detector.py"]
        AD --> STL["STL period=7, robust<br/>abs residual over 3 sigma"]
        AD --> ZS["Global Z-score<br/>abs z over 3"]
        AD --> IF["IsolationForest<br/>contamination=0.015, random_state=42"]
        STL --> PROC["Data/processed_cur_data.csv"]
        ZS --> PROC
        IF --> PROC
    end

    subgraph out ["Evaluation and UI"]
        PROC --> EV["Src/evaluator.py<br/>Precision, Recall, F1"]
        PROC --> UI["Dashboard/app.py<br/>Streamlit + Plotly"]
    end
```

| Stage | File | Role |
| --- | --- | --- |
| Generate | `Src/data_generator.py` | Daily index, trend, weekday seasonality, noise (`seed=42`), six injected spikes |
| Detect | `Src/anomaly_detector.py` | STL, Z-score, and Isolation Forest on `DailyCost_USD` |
| Evaluate | `Src/evaluator.py` | Compare flag columns to `Is_Anomaly` |
| Present | `Dashboard/app.py` | Load the processed CSV, recompute metrics, plot detections |

Paths are relative to the **repository root**. Detection writes `Data/processed_cur_data.csv`; evaluation and the dashboard only read that file.

---

## Comparative Benchmark Results

Metrics below are from `Src/evaluator.py` on the committed `Data/processed_cur_data.csv` (scikit-learn 1.10.0, `zero_division=0`). Labels are the six injected anomalies. Detectors are unsupervised: `Is_Anomaly` is not an input at fit time. There is no train/test split; the full 486-day window is scored.

- **Precision** — of the days a model flagged, how many were injected anomalies  
- **Recall** — of the six injected anomalies, how many the model flagged  
- **F1** — harmonic mean of precision and recall

| Model | Flags | TP | FP | FN | TN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| STL | 6 | 6 | 0 | 0 | 480 | **1.00** | **1.00** | **1.00** |
| Z-score | 5 | 5 | 0 | 1 | 480 | **1.00** | 0.83 | 0.91 |
| Isolation Forest | 8 | 5 | 3 | 1 | 477 | 0.62 | 0.83 | 0.71 |

The diagnostic case is **22 February 2025** (Saturday, $171.98). The generator added a fixed **+$85** on a weekend baseline. Global Z ≈ **1.24**, so Z-score does not flag it. Isolation Forest also misses it and additionally flags three non-injected days ($82.28, $79.53, $184.67). STL residual ≈ **80.61** exceeds the 3σ residual threshold (≈ **54.25**) and recovers all six injected points with no extra alarms.

On this synthetic design, STL is the only method that is both seasonally aware and perfectly precise. These numbers are **not** a claim that STL is best on real billing data.

An older console screenshot (`ModelPerformansMetrikleri.png`) shows Isolation Forest at 0.75 / 1.00 / 0.86. That capture does **not** match the current processed file and is not the reported result.

---

## Interactive Dashboard

`Dashboard/app.py` is a Turkish-language Streamlit app (**Automated Cloud Cost Anomaly Detection Dashboard**). It loads the processed CSV and lets the user switch detectors. Screenshots below were taken from a live local run against the committed data.

| Implemented | Not implemented |
| --- | --- |
| Summary cards: 486 days, $66,591.66 total, $137.02 mean | Live / streaming billing feed |
| Model select box: STL, Isolation Forest, Z-score | Forecasting of future days |
| Precision, recall, F1 for the selected model | Confusion-matrix widget |
| Plotly chart of daily cost with red markers on **predicted** anomalies | Matplotlib charts |
| Detail table of true **or** predicted anomaly rows | Real-time data refresh |

**STL** — six detections, precision / recall / F1 = 1.00. The smaller February spike is visible; the table marks all six injected days as detected.

![STL dashboard](docs/screenshots/dashboard-stl-full.png)

**Z-score** — five detections. 2025-02-22 is listed as missed (recall 0.83) with no false positives (precision 1.00).

![Z-score dashboard](docs/screenshots/dashboard-zscore-full.png)

**Isolation Forest** — eight detections. Same Saturday miss, plus three false positives (precision 0.62, recall 0.83, F1 0.71).

![Isolation Forest dashboard](docs/screenshots/dashboard-isolation-forest-full.png)

**Historical CLI captures** from development (kept at the repository root). Flag counts in `ComprehensiveAnomaliler.png` match the current processed file (STL 6, Z-score 5, Isolation Forest 8). `ModelPerformansMetrikleri.png` is an earlier Isolation Forest run and is not the reported benchmark.

![Data generation](anomaliler.png)

![Detector flag counts](ComprehensiveAnomaliler.png)

![STL detections (earlier dataset)](AnomaliBulma.png)

![Earlier evaluator output](ModelPerformansMetrikleri.png)

---

## Engineering Team

Developed collaboratively as a **three-person academic team project** at **Konya Food and Agriculture University**. The dashboard header lists the same three names.

| Team member | GitHub |
| --- | --- |
| Emir Ata Karagenç | [ONLYPREVIEW](https://github.com/ONLYPREVIEW) |
| Zeki Zafer Aydınlı | [zekiaydinli](https://github.com/zekiaydinli) |
| Tolga Türkmen | — |

**Team deliverables**

- Python pipeline for synthetic cost time-series generation and unsupervised anomaly detection
- STL decomposition, global Z-score, and Isolation Forest (`Src/anomaly_detector.py`)
- Metric computation against injected labels (`Src/evaluator.py`)
- Interactive Streamlit application (`Dashboard/app.py`)

**Individual contributions of Zeki Zafer Aydınlı** (analysis, documentation, and presentation within the three-person team)

| Contribution | Scope |
| --- | --- |
| Method analysis | Technical functioning of STL decomposition, Z-score, and Isolation Forest (how each rule uses seasonality, magnitude, or isolation; why the Saturday +$85 case separates them) |
| Method comparison | Side-by-side evaluation of the three unsupervised methods on the same labelled synthetic series |
| Metric discussion | Analysis of precision, recall, and F1-score (perfect STL score; Z-score miss; Isolation Forest false positives) |
| Documentation | Creation and maintenance of this README (architecture, functionality, rerun path) |
| Results and dashboard | Preparation and presentation of analytical findings and of the interactive Streamlit dashboard |

---

## Dataset and Processing

Implemented in `Src/data_generator.py` and `Src/anomaly_detector.py`.

**Generation.** Inclusive daily range `2025-01-01` → `2026-05-01` (`freq='D'`) → **486 rows**. Service name is always `AmazonEC2`.

| Signal | Implementation |
| --- | --- |
| Level | Base cost `100.0` |
| Trend | `numpy.linspace(0, 50, n_days)` |
| Seasonality | `+20` weekdays, `−15` Saturday/Sunday |
| Noise | `N(0, 5)` after `numpy.random.seed(42)` |
| Floor | `DailyCost_USD` clipped at 0 |

**Injected anomalies** (`Is_Anomaly = True`):

| Index | Date | Weekday | Extra cost | Committed `DailyCost_USD` |
| ---: | --- | --- | --- | ---: |
| 52 | 2025-02-22 | Saturday | **+85** (contextual weekend spike) | 171.98 |
| 120 | 2025-05-01 | Thursday | `Uniform(150, 250)` | 288.33 |
| 200 | 2025-07-20 | Sunday | `Uniform(150, 250)` | 289.62 |
| 300 | 2025-10-28 | Tuesday | `Uniform(150, 250)` | 317.93 |
| 350 | 2025-12-17 | Wednesday | `Uniform(150, 250)` | 340.39 |
| 410 | 2026-02-15 | Sunday | `Uniform(150, 250)` | 292.80 |

**Committed series (measured):** mean $137.02, σ $28.10, min $79.53, max $340.39, weekday mean $146.63, weekend mean $112.79, total $66,591.66. True anomaly rate: 6/486 ≈ 1.23%.

**Processing.** There is no separate cleaning module. The detector parses dates, indexes the series for STL, fits all three methods on univariate `DailyCost_USD`, and writes:

`Date`, `Service`, `DailyCost_USD`, `Is_Anomaly`, `Residual`, `STL_Anomaly`, `Z_Score`, `ZScore_Anomaly`, `IsoForest_Label`, `IsoForest_Anomaly`.

The synthetic file has no missing days or null costs. Isolation Forest receives raw dollars (no extra scaling step).

---

## Detection Methods

All three methods are unsupervised. Only `DailyCost_USD` is used as a feature.

| Method | Type | Seasonality | Configuration in this repo |
| --- | --- | --- | --- |
| STL residual threshold | Seasonal-trend decomposition + 3σ rule | Yes (`period=7`) | `STL(..., period=7, robust=True)`; flag if `abs(Residual) > 3 * Residual.std()` |
| Global Z-score | Parametric outlier test | No | `z = (x − μ) / σ` on the full series; flag if `abs(z) > 3` |
| Isolation Forest | Unsupervised tree ensemble | No | `IsolationForest(contamination=0.015, random_state=42)`; other hyperparameters are scikit-learn defaults |

### STL decomposition

STL splits \(Y_t = T_t + S_t + R_t\). After weekly seasonality and trend are removed, large residuals are treated as anomalies. That matches this dataset: spend is designed with a weekday/weekend effect of +20 / −15.

On the committed file, residual σ ≈ 18.08, so the threshold is ≈ 54.25. The Saturday +$85 event has residual ≈ 80.61 and is flagged. **Result: P 1.00 / R 1.00 / F1 1.00.**

Limitation: period and 3σ are hardcoded heuristics for one univariate series.

### Global Z-score

Z-score asks whether a day is extreme versus the **entire** history. With μ ≈ 137.02 and σ ≈ 28.10, the upper 3σ bound is ≈ $221.33. Five injected spikes sit well above it (Z 5.38–7.24). The Saturday event (Z ≈ 1.24) does not.

**Result: P 1.00 / R 0.83 / F1 0.91** — no false positives, one contextual miss. Mean and σ are estimated on a series that already contains the spikes; the rule is not weekday-specific.

### Isolation Forest

Isolation Forest isolates points that separate after few random splits. This project calls `fit_predict` on a single-column array (`1` inlier, `-1` outlier). `contamination=0.015` targets about 1.5% of 486 rows (≈ 7.3); the committed run flags **8**. The true injected rate is 1.23%, so the model is slightly more aggressive than the label rate.

**Result: P 0.62 / R 0.83 / F1 0.71.** Same Saturday miss as Z-score, plus false positives on 2025-02-08 ($82.28), 2025-03-16 ($79.53, series minimum), and 2026-04-24 ($184.67). With one feature, low weekend spend can look “isolated” even when it follows the designed seasonality.

Tree structure can vary across scikit-learn versions even with `random_state=42`. Reported figures match sklearn 1.10.0 on the committed processed file.

---

## Technology Stack

From `requirements.txt` and the import graph. Versions are **not pinned** in the repo; the versions in parentheses were used to reproduce the metrics above.

| Layer | Libraries |
| --- | --- |
| Language | Python 3.10+ (verified on 3.12.3) |
| Data | pandas, NumPy |
| Time-series statistics | statsmodels (`STL`) |
| Machine learning | scikit-learn (Isolation Forest, precision / recall / F1) |
| Dashboard | Streamlit |
| Charts | Plotly (`plotly.graph_objects`) |

Matplotlib is not a dependency.

---

## Repository Structure

```text
Anomaly-Detection/
├── Dashboard/app.py                 # Streamlit evaluation UI
├── Data/synthetic_cur_data.csv      # Generated series + injected labels
├── Data/processed_cur_data.csv      # Detector scores and flags
├── Src/data_generator.py
├── Src/anomaly_detector.py
├── Src/evaluator.py
├── docs/screenshots/                # Dashboard captures used above
├── requirements.txt
└── README.md
```

Dashboard screenshots used in this README: `docs/screenshots/`. Historical terminal captures: `anomaliler.png`, `AnomaliBulma.png`, `ComprehensiveAnomaliler.png`, `ModelPerformansMetrikleri.png`.

---

## Installation and Usage

Python 3.10+ required. Run every command from the **repository root**.

```bash
git clone https://github.com/zekiaydinli/Anomaly-Detection.git
cd Anomaly-Detection

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Committed CSVs are enough to open the dashboard. Regenerating data is optional:

```bash
python3 Src/data_generator.py && python3 Src/anomaly_detector.py && python3 Src/evaluator.py
streamlit run Dashboard/app.py
```

Expected evaluator output on the committed processed file:

```text
STL        Precision 1.00  Recall 1.00  F1-Score 1.00
ZScore     Precision 1.00  Recall 0.83  F1-Score 0.91
IsoForest  Precision 0.62  Recall 0.83  F1-Score 0.71
```

The dashboard defaults to `http://localhost:8501`.

---

## Applications and Competencies

The implementation is synthetic and offline. Analogous questions in practice:

| Domain | Question this design illustrates |
| --- | --- |
| Cloud FinOps | Which days of spend break trend and weekly seasonality? |
| IT operations | Which spikes deserve review versus expected weekday/weekend variation? |
| Controlling | What does a seasonal model add over a simple 3σ cost policy? |
| Method selection | When is a transparent statistical rule enough, and when does decomposition change the alert list? |

| Lens | Team repository | Individual (Zeki Zafer Aydınlı) |
| --- | --- | --- |
| Software engineering | Multi-script pipeline, Streamlit app, file-based stage contracts | README: architecture, functionality, installation and rerun path |
| Data analytics | Synthetic series, STL, Z-score, Isolation Forest, P/R/F1 in code | Analysis of how the three methods work; comparison of their scores |
| Consulting / BA | Dashboard a stakeholder can click through | Preparation and presentation of findings and of the Streamlit UI |

---

## Limitations and Future Work

**Limits of the current code**

- Synthetic data only; no AWS CUR / Azure / GCP connector
- One univariate series; no account, region, or product mix
- Labels are injected; quality tracks those six spikes
- No hold-out split, no forecasting, no streaming
- Hardcoded dates, indices, STL period, Z cutoff, and contamination
- Dashboard UI is Turkish
- Unpinned dependencies
- No tests or CI in this repository

**Possible extensions (not implemented)**

- Real or anonymised billing extracts with the same evaluation harness
- Multivariate Isolation Forest (service, family, region)
- Weekday-specific or rolling Z-score as a second statistical baseline
- Pinned dependencies, config file, metric-regression tests
- English UI and a confusion-matrix panel

The original team repository does not include a license file.
