import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for saving files
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("data/raw/creditcard.csv")
fraud = df[df["Class"] == 1]
legit = df[df["Class"] == 0]

dark = "#0D1117"
card = "#161B22"

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.patch.set_facecolor(dark)

for ax in axes:
    ax.set_facecolor(card)
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363D")

# Chart 1: Class imbalance bar chart
counts = df["Class"].value_counts()
bars = axes[0].bar(
    ["Legit", "Fraud"], counts.values,
    color=["#2ECC71", "#E74C3C"],
    edgecolor="#30363D"
)
axes[0].set_title("Class Distribution (Extreme Imbalance)", fontsize=12, fontweight="bold")
axes[0].set_ylabel("Transaction Count")
for bar, val in zip(bars, counts.values):
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1000,
        f"{val:,}", ha="center", color="white", fontsize=10, fontweight="bold"
    )

# Chart 2: Amount distribution (fraud vs legit, log scale)
axes[1].hist(np.log1p(legit["Amount"]), bins=60, alpha=0.7,
             color="#2ECC71", label="Legit", density=True)
axes[1].hist(np.log1p(fraud["Amount"]), bins=60, alpha=0.8,
             color="#E74C3C", label="Fraud", density=True)
axes[1].set_title("Amount Distribution (log1p)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("log1p(Amount)")
axes[1].legend(facecolor=card, labelcolor="white")

# Chart 3: Fraud by hour of day
hour      = (df["Time"] // 3600) % 24
fraud_hour = (fraud["Time"] // 3600) % 24
axes[2].hist(hour, bins=24, alpha=0.5, color="#2ECC71", label="Legit", density=True)
axes[2].hist(fraud_hour, bins=24, alpha=0.8, color="#E74C3C", label="Fraud", density=True)
axes[2].set_title("Fraud by Hour of Day", fontsize=12, fontweight="bold")
axes[2].set_xlabel("Hour")
axes[2].legend(facecolor=card, labelcolor="white")

fig.suptitle("EDA: Credit Card Fraud Detection",
             fontsize=15, fontweight="bold", color="white")
plt.tight_layout()
plt.savefig("notebooks/eda_01_distributions.png", dpi=150,
            bbox_inches="tight", facecolor=dark)
plt.close()
print("Plot 1 saved: eda_01_distributions.png")



v_cols = [f"V{i}" for i in range(1, 29)]

# Calculate Cohen's d for each V feature
cohens_d = {}
for v in v_cols:
    m1, s1 = fraud[v].mean(), fraud[v].std()
    m2, s2 = legit[v].mean(), legit[v].std()
    pooled  = np.sqrt((s1**2 + s2**2) / 2)
    cohens_d[v] = abs(m1 - m2) / (pooled + 1e-9)

top10 = sorted(cohens_d, key=cohens_d.get, reverse=True)[:10]
print("Top 10 features by Cohen's d:")
for v in top10:
    print(f"  {v}: d = {cohens_d[v]:.3f}")

fig, axes = plt.subplots(2, 5, figsize=(22, 8))
fig.patch.set_facecolor(dark)
axes = axes.flatten()

for i, col in enumerate(top10):
    ax = axes[i]
    ax.set_facecolor(card)
    ax.tick_params(colors="white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363D")

    ax.hist(legit[col].clip(-5, 5), bins=60, alpha=0.6,
            color="#2ECC71", density=True, label="Legit")
    ax.hist(fraud[col].clip(-5, 5), bins=60, alpha=0.8,
            color="#E74C3C", density=True, label="Fraud")
    ax.set_title(f"{col}  (d={cohens_d[col]:.2f})", fontsize=10, fontweight="bold")
    if i == 0:
        ax.legend(facecolor=card, labelcolor="white", fontsize=8)

fig.suptitle("Top 10 Most Discriminative Features (Cohen's d)",
             fontsize=15, fontweight="bold", color="white")
plt.tight_layout()
plt.savefig("notebooks/eda_02_feature_separation.png", dpi=150,
            bbox_inches="tight", facecolor=dark)
plt.close()
print("Plot 2 saved: eda_02_feature_separation.png")


fig, axes = plt.subplots(1, 2, figsize=(16, 5))
fig.patch.set_facecolor(dark)

for ax in axes:
    ax.set_facecolor(card)
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363D")

bins   = [0, 1, 10, 50, 200, 500, 2000, np.inf]
labels = ["<$1", "$1-10", "$10-50", "$50-200", "$200-500", "$500-2k", ">$2k"]
df["Amount_bin"] = pd.cut(df["Amount"], bins=bins, labels=labels)
fraud_rates = df.groupby("Amount_bin", observed=True)["Class"].mean() * 100

# Color by risk level
colors = [
    "#2ECC71" if v < 0.5 else "#F39C12" if v < 2 else "#E74C3C"
    for v in fraud_rates.values
]

bars = axes[0].bar(labels, fraud_rates.values,
                   color=colors, edgecolor="#30363D")
axes[0].set_title("Fraud Rate by Amount Range", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Amount Range")
axes[0].set_ylabel("Fraud Rate (%)")
axes[0].set_xticklabels(labels, rotation=30, ha="right")
for bar, val in zip(bars, fraud_rates.values):
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.02,
        f"{val:.2f}%", ha="center", color="white", fontsize=9
    )

# Boxplot: Amount comparison fraud vs legit
bp_data = [np.log1p(legit["Amount"].sample(1000, random_state=42)),
           np.log1p(fraud["Amount"])]
bp = axes[1].boxplot(bp_data, labels=["Legit (sample)", "Fraud"],
                     patch_artist=True, notch=True,
                     medianprops=dict(color="white", linewidth=2))
bp["boxes"][0].set_facecolor("#2ECC71")
bp["boxes"][1].set_facecolor("#E74C3C")
for element in ["whiskers", "caps"]:
    for item in bp[element]:
        item.set_color("white")
axes[1].set_title("Amount Boxplot: Fraud vs Legit", fontsize=12, fontweight="bold")
axes[1].set_ylabel("log1p(Amount)")

fig.suptitle("Transaction Amount Analysis",
             fontsize=15, fontweight="bold", color="white")
plt.tight_layout()
plt.savefig("notebooks/eda_03_amount_analysis.png", dpi=150,
            bbox_inches="tight", facecolor=dark)
plt.close()
print("Plot 3 saved: eda_03_amount_analysis.png")