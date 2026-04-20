# 🔐 Cybercrime Data Analysis

A data analysis project that automates the detection of suspicious patterns and anomalies in cybercrime datasets. Uses Python, Pandas, Seaborn, and Scikit-learn to clean, explore, visualise, and flag anomalous incidents in real time.

## 🚀 Features
- Synthetic cybercrime dataset generation (1,000+ records)
- Exploratory Data Analysis (EDA) with 6 visualisation charts
- Anomaly detection using Isolation Forest (ML)
- Summary report with key statistics
- CSV export of flagged anomalies

## 🛠️ Tech Stack
| Layer | Technology |
|-------|-----------|
| Language | Python |
| Data Processing | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| ML / Anomaly Detection | Scikit-learn (Isolation Forest) |
| Output | CSV, PNG charts |

## 📁 Project Structure
```
cybercrime-data-analysis/
├── analysis.py                    # Main analysis script
├── requirements.txt
├── README.md
├── cybercrime_dataset.csv         # Generated after running
├── cybercrime_with_anomalies.csv  # Output with anomaly flags
└── cybercrime_analysis.png        # Dashboard chart
```

## ⚙️ Setup & Run

```bash
git clone https://github.com/lakshmigeetha-cmd/cybercrime-data-analysis.git
cd cybercrime-data-analysis
pip install -r requirements.txt
python analysis.py
```

## 📊 Analysis Performed
- **Attack type distribution** — Phishing, Ransomware, DDoS, SQL Injection, etc.
- **Severity breakdown** — Low / Medium / High / Critical pie chart
- **Yearly trend** — Incidents over 2020–2024
- **Country mapping** — Most targeted nations
- **Industry financial loss** — Sector-wise median loss in USD
- **Response time distribution** — Average time to respond to incidents
- **Anomaly detection** — Isolation Forest flags top 5% outliers

## 👩‍💻 Author
**GeethaLakshmi** — [LinkedIn](https://www.linkedin.com/in/geetha-lakshmi-130456330) · [GitHub](https://github.com/lakshmigeetha-cmd)
