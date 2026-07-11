import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

print("--- 1. Initial Dataset Profiling ---")
np.random.seed(42)
n_rows = 1000
data = {
    'Transaction_ID': range(1001, 1001 + n_rows),
    'Customer_Age': np.random.choice([25, 34, 45, np.nan, 52, 61], size=n_rows),
    'Income_Raw': np.random.choice(['$50,000', '$75,000', '$120,000', 'MISSING', '$95,000'], size=n_rows),
    'Purchase_Amount': np.random.exponential(scale=200, size=n_rows) + 10,
    'Satisfaction_Score': np.random.choice([1, 2, 3, 4, 5], size=n_rows, p=[0.05, 0.1, 0.15, 0.3, 0.4]),
    'Region': np.random.choice(['North', 'East', 'South', 'West', np.nan], size=n_rows, p=[0.3, 0.3, 0.2, 0.15, 0.05]),
    'Abandoned_Cart_Rate': np.random.beta(a=0.5, b=2, size=n_rows) * 100,
    'Irrelevant_Blank_Col': [np.nan] * n_rows
}
df = pd.DataFrame(data)
df = pd.concat([df, df.iloc[:15]], ignore_index=True)

print(f"DataFrame Shape: {df.shape}")
print("\nFirst 5 Rows:")
print(df.head())
print("\nColumn Data Types:")
print(df.dtypes)

print("\n--- 2. Null Value Analysis ---")
null_counts = df.isnull().sum()
null_percentages = (null_counts / df.shape[0]) * 100
null_df = pd.DataFrame({'Null Count': null_counts, 'Percentage (%)': null_percentages})
print(null_df)

high_null_cols = null_df[null_df['Percentage (%)'] > 20].index.tolist()
print(f"\nColumns exceeding 20% null rate: {high_null_cols}")

for col in df.select_dtypes(include=[np.number]).columns:
    if col not in high_null_cols and df[col].isnull().any():
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        print(f"Imputed missing values in numeric '{col}' with median: {median_val}")

df.drop(columns=high_null_cols, errors='ignore', inplace=True)

print("\n--- 3. Duplicate Detection & Removal ---")
duplicate_count = df.duplicated().sum()
print(f"Number of duplicate rows found: {duplicate_count}")

initial_rows = df.shape[0]
df.drop_duplicates(inplace=True)
removed_rows = initial_rows - df.shape[0]
print(f"Rows removed: {removed_rows}. New shape: {df.shape}")

print("\n--- 4. Data Type Correction ---")
mem_before = df.memory_usage(deep=True).sum()

df['Income'] = df['Income_Raw'].str.replace('$', '', regex=False).str.replace(',', '', regex=False)
df['Income'] = pd.to_numeric(df['Income'], errors='coerce')
df['Income'] = df['Income'].fillna(df['Income'].median())
df.drop(columns=['Income_Raw'], inplace=True)

df['Region'] = df['Region'].fillna('Unknown').astype('category')

mem_after = df.memory_usage(deep=True).sum()
print(f"Memory Usage Before: {mem_before / 1024:.2f} KB")
print(f"Memory Usage After: {mem_after / 1024:.2f} KB")
print(f"Memory saved: {((mem_before - mem_after) / mem_before) * 100:.2f}%")

print("\n--- 5. Descriptive Statistics & Skewness ---")
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if 'Transaction_ID' in numeric_cols: numeric_cols.remove('Transaction_ID')

print(df[numeric_cols].describe())

skewness_dict = {}
for col in numeric_cols:
    skew_val = df[col].skew()
    skewness_dict[col] = skew_val
    print(f"Skewness of '{col}': {skew_val:.4f}")

highest_skew_col = max(skewness_dict, key=lambda k: abs(skewness_dict[k]))
print(f"\nColumn with highest absolute skewness: {highest_skew_col} (Skew: {skewness_dict[highest_skew_col]:.4f})")

print("\n--- 6. Outlier Profiling (IQR Method) ---")
iqr_target_cols = ['Purchase_Amount', 'Income']
for col in iqr_target_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
    print(f"Column '{col}' -> Outliers detected: {len(outliers)} rows (Bounds: [{lower_bound:.2f}, {upper_bound:.2f}])")

print("\n--- 7. Generating Visualizations ---")
fig, axes = plt.subplots(3, 2, figsize=(16, 18))
axes = axes.flatten()

axes[0].plot(df.index[:100], df['Purchase_Amount'].iloc[:100], color='royalblue', alpha=0.8)
axes[0].set_title('Line Plot: Purchase Amount (First 100 Index Sequences)')
axes[0].set_xlabel('Row Index Order')
axes[0].set_ylabel('Purchase Amount ($)')

region_means = df.groupby('Region', observed=False)['Purchase_Amount'].mean()
axes[1].bar(region_means.index.astype(str), region_means.values, color='teal', edgecolor='black')
axes[1].set_title('Bar Chart: Mean Purchase Amount across Regions')
axes[1].set_xlabel('Geographic Region')
axes[1].set_ylabel('Mean Purchase Amount ($)')

sns.histplot(df[highest_skew_col], bins=20, kde=True, ax=axes[2], color='crimson')
axes[2].set_title(f'Histogram: Distribution of {highest_skew_col} (Highly Skewed)')
axes[2].set_xlabel(highest_skew_col)
axes[2].set_ylabel('Frequency Count')

sns.scatterplot(x='Income', y='Purchase_Amount', data=df, ax=axes[3], alpha=0.6, color='forestgreen')
axes[3].set_title('Scatter Plot: Income Level vs Purchase Amount')
axes[3].set_xlabel('Income ($)')
axes[3].set_ylabel('Purchase Amount ($)')

sns.boxplot(x='Region', y='Purchase_Amount', data=df, ax=axes[4], palette='Set2')
axes[4].set_title('Box Plot: Purchase Amount Spread by Region Category')
axes[4].set_xlabel('Region')
axes[4].set_ylabel('Purchase Amount ($)')

fig.delaxes(axes[5])
plt.tight_layout()
plt.savefig('eda_plots.png')
print("Core visualizations successfully saved to 'eda_plots.png'")

print("\n--- 8. Pearson Correlation Heatmap ---")
pearson_corr = df[numeric_cols].corr(method='pearson')
plt.figure(figsize=(8, 6))
sns.heatmap(pearson_corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title('Pearson Linear Correlation Coefficients')
plt.tight_layout()
plt.savefig('correlation_heatmap.png')

corr_matrix_abs = pearson_corr.abs()
np.fill_diagonal(corr_matrix_abs.values, 0)
highest_corr_pair = corr_matrix_abs.unstack().idxmax()
highest_corr_val = pearson_corr.loc[highest_corr_pair[0], highest_corr_pair[1]]
print(f"Highest absolute Pearson correlation pair: {highest_corr_pair} (r = {highest_corr_val:.4f})")

print("\n--- Advanced A: Imputation Strategy Analysis ---")
sorted_skew = sorted(skewness_dict.items(), key=lambda x: abs(x[1]), reverse=True)
top_2_skewed = [sorted_skew[0][0], sorted_skew[1][0]]

for col in top_2_skewed:
    print(f"Column '{col}': Pre-imputation Mean = {df[col].mean():.4f} | Median = {df[col].median():.4f}")
print(f"Verifying zero structural remaining nulls:\n{df[top_2_skewed].isnull().sum()}")

print("\n--- Advanced B: Spearman vs Pearson Contrast ---")
spearman_corr = df[numeric_cols].corr(method='spearman')
diff_matrix = (spearman_corr - pearson_corr).abs()

diff_pairs = []
for i in range(len(numeric_cols)):
    for j in range(i + 1, len(numeric_cols)):
        c1, c2 = numeric_cols[i], numeric_cols[j]
        diff_pairs.append(((c1, c2), diff_matrix.loc[c1, c2], pearson_corr.loc[c1, c2], spearman_corr.loc[c1, c2]))

diff_pairs = sorted(diff_pairs, key=lambda x: x[1], reverse=True)
print("\nTop 3 Column Pairs with Largest Absolute Difference |Spearman - Pearson|:")
for pair, diff_val, p_val, s_val in diff_pairs[:3]:
    print(f"Pair {pair}: Difference = {diff_val:.4f} [Pearson: {p_val:.4f}, Spearman: {s_val:.4f}]")

print("\n--- Advanced C: Grouped Aggregation Profile ---")
grouped_metrics = df.groupby('Region', observed=False)['Purchase_Amount'].agg(['mean', 'std', 'count'])
print(grouped_metrics)

df.to_csv('cleaned_data.csv', index=False)
print("\nSuccess: Saved sanitized operational dataset to 'cleaned_data.csv'")
