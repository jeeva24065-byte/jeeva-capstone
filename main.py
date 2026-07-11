import numpy as np
import pandas as pd

# 1. Generate 1,000 rows of simulated client data
np.random.seed(42)
n_rows = 1000
data = {
    "Timestamp": pd.date_range(start="2026-01-01", periods=n_rows, freq="H"),
    "Metric_A": np.random.exponential(scale=2.0, size=n_rows),
    "Metric_B": np.random.normal(loc=50, scale=10, size=n_rows),
    "Metric_C": np.random.lognormal(mean=1.5, sigma=0.75, size=n_rows),
    "Object_Numeric": np.random.choice(["10.5", "20.3", "30.1", "NaN"], size=n_rows),
    "Region": np.random.choice(["North", "South", "East", "West"], size=n_rows),
    "Excessive_Nulls": [np.nan if i % 4 != 0 else i for i in range(n_rows)],
}
df_raw = pd.DataFrame(data)

# 2. Inject random missing values and duplicates for the assignment scenario
df_raw.loc[df_raw.sample(frac=0.05).index, "Metric_A"] = np.nan
df_raw.loc[df_raw.sample(frac=0.08).index, "Metric_B"] = np.nan
df_raw = pd.concat([df_raw, df_raw.iloc[10:20]], ignore_index=True)

# 3. Save the file to your computer folder automatically
df_raw.to_csv("raw_data.csv", index=False)
print("Success! 'raw_data.csv' has been created and saved in your current folder.")
