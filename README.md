# Time-Series Anomaly Detection & Analytics Dashboard

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![statsmodels](https://img.shields.io/badge/statsmodels-STL-0A6EBD)](https://www.statsmodels.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/)

A three-person academic project at **Konya Food and Agriculture University**. The team built a Python pipeline that generates a synthetic daily cloud-cost series, injects labelled spikes, and compares three unsupervised detectors — **STL residual thresholding**, **global Z-score**, and **Isolation Forest** — using precision, recall, and F1-score. A Streamlit app shows the same comparison.

The work is retrospective detection on a static CSV. It does not forecast future costs. This repository is a public fork of [ONLYPREVIEW/Anomaly-Detection](https://github.com/ONLYPREVIEW/Anomaly-Detection).

---

## Project Overview

Daily spend here combines a slow trend, a weekday/weekend cycle, and noise. A Saturday that is expensive *for a Saturday* can still sit near the global mean, so a detector that ignores seasonality will miss it — or, if it is too aggressive, flag ordinary low-spend days.

The pipeline:

1. Builds 486 daily `AmazonEC2` costs (`2025-01-01` to `2026-05-01`).
2. Injects six labelled anomalies, including one smaller weekend spike.
3. Fits the three detectors on `DailyCost_USD` only (`Is_Anomaly` is unused at fit time).
4. Scores flags against the injected labels in `Src/evaluator.py`.
5. Loads the processed file in `Dashboard/app.py`.

Scripts talk through CSV files in `Data/`. There is no live billing feed, API, or database. Run everything from the repository root.

---

## System Architecture

```mermaid
flowchart TB
    subgraph gen ["Data generation"]
        DG["Src/data_generator.py"]
        DG --> SYN["Data/synthetic_cur_data.csv"]
    end

    subgraph det ["Unsupervised detection"]
        SYN --> AD["Src/anomaly_detector.py"]
        AD --> STL["STL period=7, robust, abs residual over 3 sigma"]
        AD --> ZS["Global Z-score, abs z over 3"]
        AD --> IF["IsolationForest contamination=0.015, random_state=42"]
        STL --> PROC["Data/processed_cur_data.csv"]
        ZS --> PROC
        IF --> PROC
    end

    subgraph out ["Evaluation and UI"]
        PROC --> EV["Src/evaluator.py"]
        PROC --> UI["Dashboard/app.py"]
    end
```

---

## Dataset and Detection Methods

`Src/data_generator.py` uses `numpy.random.seed(42)`. Cost is base 100, plus a linear trend of 0→50, weekday +20 / weekend −15, and `N(0, 5)` noise. Values are clipped at 0.

Six rows are labelled anomalies. Five of them add `Uniform(150, 250)`. Index 52 (**22 February 2025**, Saturday) adds a fixed **+$85** on a weekend baseline (committed cost $171.98). That point is the main diagnostic case: high for a Saturday, not extreme versus the full series (global Z ≈ 1.24).

Committed series (486 days, 6 / 486 ≈ 1.23% labelled): mean $137.02, σ $28.10, min $79.53, max $340.39.

`Src/anomaly_detector.py` parses dates, indexes the series for STL, and writes residual, Z-score, and boolean flag columns. There is no imputation or extra scaling.

| Method | Configuration | Why it matters here |
| --- | --- | --- |
| STL | `STL(..., period=7, robust=True)`; flag if `abs(Residual) > 3 * Residual.std()` | Removes weekly seasonality before thresholding. Residual σ ≈ 18.08, so the cutoff is ≈ 54.25. The Saturday residual ≈ 80.61 is flagged. |
| Z-score | `z = (x − μ) / σ` on the full series; flag if `abs(z) > 3` | Ignores weekdays. Upper 3σ ≈ $221.33. Five large spikes exceed it; 22 February does not. |
| Isolation Forest | `IsolationForest(contamination=0.015, random_state=42)` on `DailyCost_USD`; other hyperparameters are scikit-learn defaults | Univariate isolation by magnitude. `contamination=0.015` is a bit above the 1.23% label rate; the committed run flags 8 days. |

All three methods are unsupervised. Isolation Forest figures below were reproduced with scikit-learn 1.10.0; tree structure can still vary across library versions.

---

## Benchmark Results

Scored on the committed `Data/processed_cur_data.csv` with `precision_score` / `recall_score` / `f1_score` (`zero_division=0`). No train/test split — the full 486-day window is evaluated.

| Method | Precision | Recall | F1-Score |
| --- | ---: | ---: | ---: |
| STL | 1.00 | 1.00 | 1.00 |
| Z-score | 1.00 | 0.83 | 0.91 |
| Isolation Forest | 0.62 | 0.83 | 0.71 |

STL recovers all six injected points and raises no extra flags. Z-score and Isolation Forest both miss 22 February 2025. Isolation Forest also flags three non-injected days ($82.28, $79.53, $184.67).

These scores describe this synthetic design. They do not imply the same ranking on real billing data. An older evaluator capture in the repo (`ModelPerformansMetrikleri.png`) shows Isolation Forest at 0.75 / 1.00 / 0.86; that run does not match the current processed file.

---

## Interactive Dashboard

`Dashboard/app.py` is a Turkish-language Streamlit page. It reads `Data/processed_cur_data.csv`, shows day count / total / mean cost, lets you switch STL, Isolation Forest, or Z-score, recomputes precision / recall / F1 for that choice, plots daily cost in Plotly with red markers on **predicted** anomalies, and lists rows that are true or predicted anomalies.

It does not stream live data, draw a confusion matrix, or forecast.

**STL** (6 detections, 1.00 / 1.00 / 1.00), including the smaller February spike:

![STL dashboard](dashboard-stl-full.png)

**Z-score** (5 detections, 1.00 / 0.83 / 0.91); 2025-02-22 is missed:

![Z-score dashboard](dashboard-zscore-full.png)

**Isolation Forest** (8 detections, 0.62 / 0.83 / 0.71); same miss plus three false positives:

![Isolation Forest dashboard](dashboard-isolation-forest-full.png)

---

## Engineering Team and Contributions

Developed as a three-person academic team at Konya Food and Agriculture University. The dashboard header lists the same names:

- [Emir Ata Karagenç](https://github.com/ONLYPREVIEW)
- [Zeki Zafer Aydınlı](https://github.com/zekiaydinli)
- Tolga Türkmen

The Python generator, detectors (`Src/anomaly_detector.py`), evaluator, and Streamlit app are **team** deliverables.

Within that team, Zeki Zafer Aydınlı’s work was:

- analysing how STL decomposition, Z-score, and Isolation Forest actually behave on this series (including why the Saturday +$85 case separates them);
- comparing and evaluating the three methods side by side;
- analysing and discussing precision, recall, and F1-score;
- creating and maintaining the project documentation, including architecture and functionality;
- preparing and presenting the analytical findings and the interactive Streamlit dashboard.

---

## Technology Stack and Installation

Python 3.10+ (checked on 3.12.3): pandas, NumPy, statsmodels (`STL`), scikit-learn, Streamlit, Plotly. Matplotlib is not used. Versions are unpinned in `requirements.txt`.

```bash
git clone https://github.com/zekiaydinli/Anomaly-Detection.git
cd Anomaly-Detection
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Committed CSVs are enough for the dashboard. Regenerating data is optional:

```bash
python3 Src/data_generator.py && python3 Src/anomaly_detector.py && python3 Src/evaluator.py
streamlit run Dashboard/app.py
```

Expected evaluator output on the committed processed file: STL 1.00 / 1.00 / 1.00, Z-score 1.00 / 0.83 / 0.91, Isolation Forest 0.62 / 0.83 / 0.71. Dashboard: `http://localhost:8501`.

---

## Limitations and Future Improvements

The series is synthetic and univariate. Labels are the six injected spikes. Parameters (dates, indices, STL period, Z cutoff, contamination) are hardcoded. There is no hold-out split, no forecasting, and no streaming. The UI is Turkish. Dependencies are unpinned; there are no tests or CI.

Possible follow-ups: real or anonymised billing extracts, multivariate Isolation Forest, weekday-specific or rolling Z-score, pinned versions, tests, and an English UI. The original team repository does not include a license file.
