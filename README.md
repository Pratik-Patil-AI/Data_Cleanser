# 🏥 Data Cleaning on Patient Health Records

**Fixing missing values and outliers so the data is ready to predict disease risk.**

A messy healthcare dataset (5,000 patients) is checked, filled, cleaned of outliers and saved as a machine-learning-ready file. Several methods are tried, compared with numbers, and explained.

---

## 📌 Contents
1. [Project Overview](#-project-overview)
2. [Files](#-files)
3. [Dataset](#-dataset)
4. [What was done](#-what-was-done)
5. [Charts](#-charts)
6. [Key Findings](#-key-findings)
7. [How to Run](#-how-to-run)
8. [Limits](#-limits)

---

## 🎯 Project Overview
| | |
|---|---|
| **Role** | Data Analyst at a healthcare company |
| **Problem** | Patient records have missing values and wrong readings (outliers) |
| **Goal** | Clean the data so it can predict `disease_risk` (0 = low, 1 = high) |
| **Skills** | Missing-value analysis, imputation (Simple, KNN, MICE), outlier detection (Z-score, IQR, Percentile), Winsorization, before/after comparison |

## 📁 Files
```
├── Data_Cleaning_Missing_Values_and_Outliers.ipynb   # All code, results and explanations
├── data/
│   ├── patient_health_records.csv                    # Raw data (5,000 rows)
│   └── patient_health_records_cleaned.csv            # Final clean data
├── images/                                           # The 18 charts shown in this README (taken from the notebook)
└── README.md
```

## 🗂 Dataset
Synthetic patient records (seed = 42). BMI, blood pressure, cholesterol and glucose go up with age, and the target depends on them. Missing values and outliers were added on purpose.

| Column | Type | Meaning | Problems |
|---|---|---|---|
| `patient_id` | Text | Unique patient ID | none |
| `age` | Integer | Age in years | 3.8 % missing |
| `gender` | Category | Male / Female | 3.0 % missing |
| `region` | Category | North / South / East / West | 5.5 % missing |
| `bmi` | Float | Body Mass Index | 7.4 % missing + outliers |
| `blood_pressure` | Float | Systolic BP (mmHg) | outliers only |
| `cholesterol` | Float | mg/dL | 9.2 % missing + outliers |
| `glucose` | Float | Fasting glucose, mg/dL | 9.9 % missing + outliers |
| `disease_risk` | Binary | Target (0 = low, 1 = high), ~27.5 % high | none |

The gaps are **not random** (for example BMI is missing more often for patients aged 60+, cholesterol in the East, glucose for patients with BMI under 25), like real reporting gaps.

## 🔬 What was done

### Part A – Missing values
- Missing-value report and map, and a check of whether the gaps are random
- **Simple Imputer** (BMI: mean vs median; region: most common value)
- **Most common value** for gender
- **Missing indicator + random sample** imputation
- **KNN Imputer** (k = 5) and **MICE** (`IterativeImputer` with Bayesian Ridge)
- **Comparison:** hide 10 % of known values, fill them, measure the error (repeated 5 times), then check ROC-AUC of a model

### Part B – Outliers
- **Z-score** (|z| > 3), **IQR** (1.5 × IQR) and **Percentile** (1st / 99th) detection
- Removing outliers vs **Winsorization** (capping at 1/99 percentiles or IQR fences)
- Before/after: data size, summary numbers, skewness, boxplots and model results

### Part C – Final dataset
Order: **cap outliers (IQR fences) → MICE for numbers → most common value for categories → check → save.**
Outliers are handled *before* filling gaps, so extreme values do not mislead KNN or MICE.

## 📊 Charts

### Looking at the data
![Target and region](images/01_target_and_region_distribution.png)
![Missing values overview](images/02_missing_values_overview.png)
*Missing values per column and a missingness map. No column is above 10 %.*

![Missingness patterns](images/03_missingness_patterns_mar.png)
*Missing values depend on age, region and BMI (not random).*

### Part A – Filling missing values
![BMI mean vs median](images/04_bmi_mean_vs_median_imputation.png)
![Categorical mode imputation](images/05_categorical_mode_imputation.png)
![Random sample imputation](images/06_random_sample_imputation_distributions.png)
![Imputation KDE comparison](images/07_imputation_methods_kde_comparison.png)

![Masking test error](images/08_imputation_masking_experiment_rmse.png)
*MICE has the lowest error on hidden values.*

![AUC by imputer](images/09_imputation_downstream_auc.png)
*Dropping incomplete rows loses 33 % of the data and gives the lowest AUC.*

### Part B – Outliers
![Outliers before](images/10_outliers_boxplots_histograms_before.png)
![Z-score outliers](images/11_zscore_outliers.png)
![IQR fences](images/12_iqr_fences.png)
![Detection method comparison](images/13_outlier_detection_method_comparison.png)
![Before vs after treatment](images/14_outliers_before_vs_after_comparison.png)
![AUC by outlier method](images/15_outlier_strategy_downstream_auc.png)

### Part C – Final clean dataset
![Final before vs after distributions](images/16_final_before_vs_after_distributions.png)
![Correlation before vs after](images/17_correlation_before_vs_after.png)
![Raw vs cleaned model results](images/18_raw_vs_cleaned_model_performance.png)

## ✅ Key Findings

| Question | Answer |
|---|---|
| Best way to fill gaps | **MICE**: average normalised RMSE 0.878 vs about 1.0 for mean/median/KNN and 1.40 for random sampling |
| Best outlier method | **Winsorization with IQR fences**: skew 7.07 → 0.30, keeps all 5,000 rows, almost the same model gain as the best row-removal method |
| Why not Z-score? | Outliers raise the mean and standard deviation, so it flags fewer points (masking effect). Its AUC (0.8034) is about the same as IQR winsorization (0.8029), but it removes 227 patients |
| Why not 1/99 percentile caps? | Glucose and blood pressure have more than 1 % wrong values, so the 99th percentile is itself an outlier |
| Effect of cleaning | Logistic Regression ROC-AUC **0.784 → 0.804** (raw → cleaned); Random Forest unchanged (~0.78) because trees handle dirty data |
| Final dataset | 5,000 rows, 0 missing values, all values inside the IQR fences (BMI floor 13.7 and glucose cap 133.8 need a medical check), class balance unchanged |

| Dataset version | LogReg AUC | Random Forest AUC | Rows |
|---|---|---|---|
| Raw, rows with missing values dropped | 0.7787 | 0.7752 | 3,332 |
| Raw, median fill, outliers kept | 0.7838 | 0.7829 | 5,000 |
| **Cleaned (this project)** | **0.8043** | 0.7824 | 5,000 |

## ▶️ How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy jupyter
jupyter notebook Data_Cleaning_Missing_Values_and_Outliers.ipynb
```
Keep the raw file in `data/`. Running all cells creates `data/patient_health_records_cleaned.csv`.

## ⚠️ Limits
- The data is **synthetic**, so results show how the methods behave, not medical facts.
- IQR capping can cut real high readings. On real data, check limits with medical guidelines or use a wider multiplier.
- Fences and imputers for the final file were fitted on all rows. For a real model, fit them on the training data only (the cross-validation pipelines in the notebook already do this). So the raw-vs-cleaned gain (0.784 → 0.804) is slightly optimistic. All AUCs are single-seed 5-fold CV.
- AUC differences between imputers are small (~0.001); the masking test is the stronger evidence.
- Glucose has 107 readings exactly at 60 mg/dL (a floor in the data); these are left as they are.
