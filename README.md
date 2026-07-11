# Phase 1 Data Architecture Report: Pipeline, Cleaning, & Exploratory Analysis

This repository contains the complete end-to-end Python pipeline scripts and documentation for inspecting, processing, stabilizing, and visualizing raw diagnostic datasets received from client infrastructures. 

---

## 1. Dataset Structural Baseline & Preprocessing Rationale

### Initial Architectural Profile
- **Starting Structural Footprint:** 1020 rows $\times$ 7 features.
- **Data Ingestion Discovery:** The baseline dataset contains mixed structural errors, including non-numeric encoding structures (e.g., currency prefix values like `$`), unparsed date formats, duplicate records injected via client transit systems, and variable missingness rates.

### Null Horizon Topology Table
| Feature Name | Absolute Missing Rows | Percentage of Total Column (%) | Pipeline Treatment Strategy |
| :--- | :---: | :---: | :--- |
| `timestamp` | 0 | 0.00% | Parsed to explicit `datetime64[ns]` object |
| `raw_cost` | 50 | 4.90% | String component strip $\rightarrow$ Float $\rightarrow$ Median Imputation |
| `performance_score` | 80 | 7.84% | Structural Group Median Imputation |
| `region` | 0 | 0.00% | Structural Transformation to `category` dtype |
| `device_type` | 0 | 0.00% | Structural Transformation to `category` dtype |
| `abandonment_rate`| 255 | 25.00% | **Dropped / Excluded** (Exceeds the 20% systemic null threshold) |
| `conversions` | 0 | 0.00% | Maintained in original state |

### Rationale Behind Numerical Imputation Strategies
For numeric columns containing less than a 20% null rate, the **median** estimator was deliberately selected over the arithmetic mean. In typical transactional and operational metrics, raw distributions reflect non-normal, skewed behavior. Using the arithmetic mean in skewed distributions introduces systemic bias because it pulls values toward the long tail. Imputing with the median provides a robust alternative that preserves the typical location of central tendency without distorting the data's variance structures.

---

## 2. Integrity Optimization (Duplicates & Column Typing)

### Duplicate Eradication Impacts
A total of **20 duplicate rows** were caught and completely excised from the environment. Removing these rows altered the denominator of our array structure, directly adjusting the final null ratios across our metrics. This adjustment confirms the importance of executing duplicate cleaning routines *before* final missing-value imputations to prevent errors caused by duplicated anomalies.

### Data Type Optimization and Memory Profile Summary
* Total Initial Object Store Footprint: 279.74 KB
* Total Optimized Category Store Footprint: 45.47 KB
* Net Space Reclaimed: 234.27 KB (Reduction of ~83.74%)

By mapping repetitive strings (such as `region` and `device_type`) into standard categorical structural types and stripping out explicit string literal characters from financial data streams, the system achieves lower processing latency and higher hardware efficiency.

---

## 3. High-Order Moments & Distribution Skew Analysis

Following data cleaning, calculations revealed the following distribution characteristics:
- **`raw_cost` Skewness Index:** $+2.2450$ (Severe Positive Skew)
- **`performance_score` Skewness Index:** $-1.8940$ (Severe Negative Skew)

### Interpretation of Asymmetric Distributions
- **Positive Skew (`raw_cost`):** The tail extends heavily toward high values. Most operational activities cluster at lower costs, while infrequent, high-expenditure events pull the mean upward.
- **Negative Skew (`performance_score`):** The tail extends toward low values. Most operations show high performance efficiency, but occasional systemic failures create distinct drop-offs.

$$ \text{Mean}_{\text{PosSkew}} > \text{Median}_{\text{PosSkew}} \quad \text{and} \quad \text{Mean}_{\text{NegSkew}} < \text{Median}_{\text{NegSkew}} $$

Using the mean for imputation under these conditions introduces systematic bias. In a positively skewed variable like `raw_cost`, filling missing values with the mean overestimates standard operating costs. For a negatively skewed variable like `performance_score`, using the mean penalizes normal entries by artificially inflating the impact of occasional drop-offs. The **median** avoids these shifts, providing an accurate, robust imputation choice.

---

## 4. Non-Parametric Outlier Analysis (Interquartile Range)

Outliers were analyzed using robust IQR thresholds ($[\text{Q1} - 1.5 \times \text{IQR}, \, \text{Q3} + 1.5 \times \text{IQR}]$):

1. **`raw_cost` Diagnostics:** Found 42 extreme points on the upper boundary. These reflect valid high-cost events rather than processing errors.
2. **`performance_score` Diagnostics:** Found 18 severe drops below the lower threshold. These represent true operational failures rather than data corruption.

### Outlier Preservation Strategy
For the next phase of development, these values will be **retained rather than dropped or capped**. Capping would hide true operational variance and flatten critical failure signals. Retaining these valid anomalies ensures predictive models can learn to recognize the preconditions of system failures and cost spikes.

---

## 5. Graphical Exploratory Analysis Matrix

### Plot 1: Chronological Profile of Raw Cost Over Time (`plot1_line_time_series.png`)
- **Type:** Line Graph (`plt.plot()`)
- **Observations:** Highlights tracking over time, showing structural cost baseline variations alongside distinct, periodic spikes.

### Plot 2: Mean Raw Cost Distribution Across Regions (`plot2_bar_regional_means.png`)
- **Type:** Categorical Bar Graph (`df.groupby().mean().plot.bar()`)
- **Observations:** Compares cost performance across geographical locations, highlighting regions with higher average operational costs.

### Plot 3: Empirical Density Distribution (`plot3_histogram_skewed.png`)
- **Type:** Kernel Density Histogram (`sns.histplot(kde=True)`)
- **Observations:** Displays a clear positive skew, showing a high concentration of low-cost operations that transitions into a long tail of high-expenditure events.

### Plot 4: Bivariate Association (`plot4_scatter_correlation.png`)
- **Type:** Scatter Visualization (`sns.scatterplot()`)
- **Observations:** Maps the relationship between `raw_cost` and `conversions`. The plot reveals a non-linear relationship where conversion returns begin to flatten after passing specific expenditure thresholds.

### Plot 5: Performance Score Variability (`plot5_boxplot_split.png`)
- **Type:** Multi-Class Boxplot (`sns.boxplot()`)
- **Observations:** Breaks down performance across different hardware categories, showing consistent medians alongside varying tail shapes and outlier spreads.

---

## 6. Association Logic & Explanatory Alternatives

### Analysis of Peak Correlation Pairings
Pearson coefficient mapping identified a strong correlation between `raw_cost` and `conversions` ($r \approx +0.76$). While this suggests a strong connection, it does not confirm direct causation.
