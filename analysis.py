"""
Cybercrime Data Analysis
Author: GeethaLakshmi
Tools: Python, Pandas, Matplotlib, Seaborn, Scikit-learn
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")

# ── 1. Generate Synthetic Dataset ─────────────────────────────────────────
np.random.seed(42)
n = 1000

attack_types   = ["Phishing", "Ransomware", "DDoS", "SQL Injection", "Malware", "Insider Threat"]
severities     = ["Low", "Medium", "High", "Critical"]
countries      = ["India", "USA", "China", "Russia", "Brazil", "Germany", "UK"]
industries     = ["Finance", "Healthcare", "Education", "Government", "Retail", "Technology"]

data = pd.DataFrame({
    "incident_id":    range(1, n + 1),
    "year":           np.random.choice([2020, 2021, 2022, 2023, 2024], n),
    "attack_type":    np.random.choice(attack_types, n, p=[0.25, 0.15, 0.20, 0.15, 0.15, 0.10]),
    "severity":       np.random.choice(severities,   n, p=[0.20, 0.35, 0.30, 0.15]),
    "country":        np.random.choice(countries, n),
    "industry":       np.random.choice(industries, n),
    "financial_loss_usd": np.random.exponential(scale=50000, size=n).round(2),
    "systems_affected":   np.random.randint(1, 500, n),
    "response_time_hrs":  np.random.gamma(shape=2, scale=12, size=n).round(1),
    "data_breached_gb":   np.random.exponential(scale=10, size=n).round(2),
})

# Inject some anomalies
data.loc[data.sample(30).index, "financial_loss_usd"] *= 20
data.loc[data.sample(20).index, "systems_affected"]   *= 15

data.to_csv("cybercrime_dataset.csv", index=False)
print(f"✅ Dataset created: {data.shape[0]} records, {data.shape[1]} columns\n")

# ── 2. Exploratory Data Analysis ──────────────────────────────────────────
print("── Dataset Overview ──")
print(data.describe(include="all").to_string())
print(f"\nMissing values:\n{data.isnull().sum()}")

# ── 3. Visualisations ─────────────────────────────────────────────────────
sns.set_theme(style="darkgrid", palette="deep")
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle("Cybercrime Data Analysis Dashboard", fontsize=16, fontweight="bold", y=1.01)

# 3a. Attack type distribution
attack_counts = data["attack_type"].value_counts()
axes[0, 0].bar(attack_counts.index, attack_counts.values, color=sns.color_palette("Blues_d", len(attack_counts)))
axes[0, 0].set_title("Attack Type Distribution")
axes[0, 0].set_xlabel("Attack Type")
axes[0, 0].set_ylabel("Count")
axes[0, 0].tick_params(axis="x", rotation=30)

# 3b. Severity breakdown
sev_order = ["Low", "Medium", "High", "Critical"]
sev_counts = data["severity"].value_counts().reindex(sev_order)
colors = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c"]
axes[0, 1].pie(sev_counts.values, labels=sev_counts.index, autopct="%1.1f%%", colors=colors, startangle=140)
axes[0, 1].set_title("Incident Severity Breakdown")

# 3c. Incidents per year
yearly = data.groupby("year").size()
axes[0, 2].plot(yearly.index, yearly.values, marker="o", color="#3498db", linewidth=2.5, markersize=8)
axes[0, 2].fill_between(yearly.index, yearly.values, alpha=0.15, color="#3498db")
axes[0, 2].set_title("Cybercrime Incidents Per Year")
axes[0, 2].set_xlabel("Year")
axes[0, 2].set_ylabel("Incidents")

# 3d. Top countries
top_countries = data["country"].value_counts().head(7)
axes[1, 0].barh(top_countries.index, top_countries.values, color=sns.color_palette("Reds_r", 7))
axes[1, 0].set_title("Incidents by Country")
axes[1, 0].set_xlabel("Count")

# 3e. Industry vs Financial Loss (boxplot)
industry_loss = data.groupby("industry")["financial_loss_usd"].median().sort_values(ascending=False)
axes[1, 1].bar(industry_loss.index, industry_loss.values, color=sns.color_palette("Purples_d", len(industry_loss)))
axes[1, 1].set_title("Median Financial Loss by Industry (USD)")
axes[1, 1].set_xlabel("Industry")
axes[1, 1].set_ylabel("Median Loss (USD)")
axes[1, 1].tick_params(axis="x", rotation=30)

# 3f. Response time distribution
axes[1, 2].hist(data["response_time_hrs"], bins=30, color="#1abc9c", edgecolor="white")
axes[1, 2].axvline(data["response_time_hrs"].mean(), color="red", linestyle="--", label=f"Mean: {data['response_time_hrs'].mean():.1f}h")
axes[1, 2].set_title("Incident Response Time Distribution")
axes[1, 2].set_xlabel("Response Time (hrs)")
axes[1, 2].set_ylabel("Frequency")
axes[1, 2].legend()

plt.tight_layout()
plt.savefig("cybercrime_analysis.png", dpi=150, bbox_inches="tight")
print("\n✅ Visualisation saved: cybercrime_analysis.png")

# ── 4. Anomaly Detection ──────────────────────────────────────────────────
print("\n── Anomaly Detection (Isolation Forest) ──")
features = data[["financial_loss_usd", "systems_affected", "data_breached_gb", "response_time_hrs"]]
iso = IsolationForest(contamination=0.05, random_state=42)
data["anomaly"] = iso.fit_predict(features)
data["anomaly_label"] = data["anomaly"].map({1: "Normal", -1: "Anomaly"})

anomalies = data[data["anomaly"] == -1]
print(f"Anomalies detected: {len(anomalies)} / {len(data)}")
print(f"\nTop anomalous incidents:\n{anomalies[['incident_id','attack_type','severity','financial_loss_usd','systems_affected']].head(10).to_string(index=False)}")

# ── 5. Summary Report ─────────────────────────────────────────────────────
print("\n── Summary Report ──")
print(f"Total incidents analysed : {len(data)}")
print(f"Most common attack       : {data['attack_type'].mode()[0]}")
print(f"Highest risk industry    : {data.groupby('industry')['financial_loss_usd'].sum().idxmax()}")
print(f"Most affected country    : {data['country'].value_counts().idxmax()}")
print(f"Avg financial loss (USD) : ${data['financial_loss_usd'].mean():,.2f}")
print(f"Avg response time (hrs)  : {data['response_time_hrs'].mean():.1f}")
print(f"Total anomalies flagged  : {len(anomalies)}")

data.to_csv("cybercrime_with_anomalies.csv", index=False)
print("\n✅ Output saved: cybercrime_with_anomalies.csv")
