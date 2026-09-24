# Time-Series Anomaly Detection & Predictive Dashboard

An end-to-end Machine Learning and statistical anomaly detection pipeline designed for time-series cost and usage data, featuring an interactive evaluation dashboard built with **Streamlit**.

---

## 👥 Engineering Team & Collaboration
Developed as a collaborative academic project at **Konya Food and Agriculture University**:
* **Emir Ata Karagenç** ([@ONLYPREVIEW](https://github.com/ONLYPREVIEW))
* **Zeki Zafer Aydınlı** ([@zeki582](https://github.com/zeki582))
* **Tolga Türkmen**

---

## 🔬 Core Detection Methods & Benchmarks
The pipeline benchmarks unsupervised anomaly detection and statistical decomposition techniques across synthetic time-series scenarios (486 days, injected edge-case anomalies):

1. **STL Decomposition (Seasonal and Trend decomposition using Loess):**
   * Configured with weekly periodicity (`period=7`) and thresholding on residuals ($> 3\sigma$).
   * Achieved perfect benchmark performance (**Precision: 1.00, Recall: 1.00, F1-Score: 1.00**).
2. **Statistical Z-Score Analysis:**
   * Global parametric outlier detection targeting standard deviation bounds ($> 3\sigma$).
   * Performance: **Precision: 1.00, Recall: 0.83, F1-Score: 0.91**.
3. **Isolation Forest (Unsupervised ML):**
   * Tree-based ensemble isolation (`contamination=0.015`).
   * Performance: **Precision: 0.62, Recall: 0.83, F1-Score: 0.71**.

---

## 📊 Interactive Streamlit Dashboard
The repository includes an interactive web interface located in `Dashboard/app.py` allowing users to:
* Inspect real-time data feeds and ground-truth anomaly flags.
* Dynamically toggle between STL, Z-Score, and Isolation Forest models.
* Evaluate dynamic confusion matrices, Precision/Recall trade-offs, and metric tables.

---

## 🛠 Tech Stack & Setup
* **Language:** Python 3.x
* **Data & ML Libraries:** Scikit-Learn, Statsmodels, Pandas, NumPy
* **Visualization & Web App:** Streamlit, Matplotlib

### Execution
```bash
# Clone the repository
git clone [https://github.com/zeki582/Anomaly-Detection.git](https://github.com/zeki582/Anomaly-Detection.git)
cd Anomaly-Detection

# Install dependencies
pip install -r requirements.txt

# Run the end-to-end pipeline
python Src/data_generator.py && python Src/anomaly_detector.py && python Src/evaluator.py

# Launch the dashboard
streamlit run Dashboard/app.py
