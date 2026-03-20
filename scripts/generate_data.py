import pandas as pd
import numpy as np
import os

os.makedirs("data/raw", exist_ok=True)

np.random.seed(42)
n = 284807

# 28 PCA-transformed features (like real dataset)
V = np.random.randn(n, 28)
time_ = np.sort(np.random.uniform(0, 172792, n))
amount = np.abs(np.random.lognormal(mean=3.5, sigma=1.8, size=n))

# Inject fraud signal (fraud correlates with extreme V values)
fraud_prob = np.full(n, 0.00172)
fraud_signal = (V[:, 0] < -2) | (V[:, 3] > 2.5) | (amount > 2000)
fraud_prob[fraud_signal] = 0.08

labels = np.random.binomial(1, fraud_prob)

df = pd.DataFrame(V, columns=[f"V{i}" for i in range(1, 29)])
df.insert(0, "Time", time_)
df["Amount"] = amount
df["Class"] = labels

df.to_csv("data/raw/creditcard.csv", index=False)
print(f"Dataset shape: {df.shape}")
print(f"Fraud rate: {df.Class.mean():.4%}")
print(df["Class"].value_counts())