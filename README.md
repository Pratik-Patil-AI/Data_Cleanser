# 🏥 Data Cleaning — Patient Health Records

Missing-value handling, outlier treatment and before/after checks on a patient health dataset,
to make it **ready for a machine learning model that predicts disease risk**.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![pandas](https://img.shields.io/badge/pandas-data-150458) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![Status](https://img.shields.io/badge/status-complete-brightgreen)

## 🎯 Goal
You are a **Data Analyst** at a healthcare company. The patient records have missing values and wrong readings
(outliers) caused by inconsistent reporting and measurement errors. The task is to clean the data and prepare it to predict **disease risk**.

**ML problem:** supervised **binary classification**. `disease_risk = 1` means high risk, `0` means low risk.

## 📁 Project Structure
```
patient-health-data-cleaning/
├── Data_Cleaning_Missing_Values_and_Outliers.ipynb   # Main notebook (already run)
├── README.md
├── data/
│   ├── patient_health_records.csv                    # Raw data (5,000 rows, 9 columns, has problems)
│   └── patient_health_records_cleaned.csv            # Clean data (5,000 rows, 9 columns)
└── images/                                           # All charts used in this README
```

## 🗂️ Dataset
`data/patient_health_records.csv` is a **synthetic** dataset made to look like real patient records
(5,000 patients, about 27.5% high risk). BMI, blood pressure, cholesterol and glucose go up with age, and the target depends on them.
Missing values and outliers were added on purpose, so the cleaning work is meaningful. No real personal data is used.

| Group | Columns | Problems |
|---|---|---|
| Patient details | patient_id, age, gender, region | age 3.8 % missing, gender 3.0 % missing, region 5.5 % missing |
| Health measures | bmi, blood_pressure, cholesterol, glucose | bmi 7.4 %, cholesterol 9.2 %, glucose 9.9 % missing, plus outliers in all four |
| Target | **disease_risk** (1 = high, 0 = low) | none |

The gaps are **not random**: BMI is missing more often for patients aged 60+, cholesterol in the East, and glucose for patients with BMI under 25.

## 🧭 What the Notebook Covers
| Part | Tasks |
|---|---|
| **A – Missing values** | Missing-value report · random or not? · Simple Imputer (mean, median, most common) · missing indicator + random sample · KNN · MICE · fair test (masking) · effect on a model |
| **B – Outliers** | Z-score · IQR · Percentile · removing outliers · Winsorization · before/after comparison · effect on a model |
| **C – Final dataset** | Build the clean file · checks · raw vs cleaned model results · summary report |

---

## 🔍 Looking at the Data
![Target and region](images/01_target_and_region_distribution.png)

**27.5%** of patients are high risk, so the classes are a bit uneven, but not badly. Regions are fairly even (North is the biggest, ~28%).
Some maximum values are clearly wrong: BMI 84.7, blood pressure 315.9, cholesterol 646.1, glucose 597.4.

## 🧩 Part A — Missing Values
![Missing values](images/02_missing_values_overview.png)

6 columns have missing values (up to **9.9%** in `glucose`). No column is above 10%, so we keep all of them. The gaps are scattered, not whole empty rows.

![Missingness patterns](images/03_missingness_patterns_mar.png)

The gaps are **not random**. BMI is missing for ~13% of patients aged 60+ (5–7% in younger groups), cholesterol for ~13.6% in the East (7.5–9% elsewhere),
and glucose for ~12.4% of patients with BMI under 25 (~7.5% otherwise). So methods that use other columns (KNN, MICE) should work better than simple filling.

### Simple filling
![BMI mean vs median](images/04_bmi_mean_vs_median_imputation.png)

The mean BMI (25.75) is higher than the median (25.40) because of extreme values. Both fills make a tall spike and reduce the standard deviation (6.50 → 6.25). The **median** is safer.

![Categorical mode imputation](images/05_categorical_mode_imputation.png)

Filling with the most common value makes that group bigger: North goes from ~28% to ~32%, Female from ~51.6% to ~53%. Fine for 3–5% missing, but it slightly changes the group shares.

### Random sample, KNN and MICE
![Random sample imputation](images/06_random_sample_imputation_distributions.png)

Random sampling keeps the shape of each column, but the filled values have nothing to do with the patient, which adds noise.

![Imputation KDE comparison](images/07_imputation_methods_kde_comparison.png)

Mean and median shrink the spread (cholesterol std 47.6 → 45.3). KNN (46.1) and MICE (45.5) use each patient's other values, so each fill is different.

### Which method is best? (masking test)
We hide 10% of known values, fill them, and measure the error (repeated 5 times).

![Masking test error](images/08_imputation_masking_experiment_rmse.png)

| Method | Average normalised RMSE (lower is better) |
|---|---|
| **MICE** | **0.878** |
| KNN (k=5) | 0.998 |
| Mean | 0.998 |
| Median | 0.999 |
| Random sample | 1.400 |

A value near 1 means "no better than guessing the column average". **MICE is about 12% more accurate**, mostly on `age` and `cholesterol`.

![AUC by imputer](images/09_imputation_downstream_auc.png)

| Method | LogReg AUC | Random Forest AUC | Rows |
|---|---|---|---|
| Mean | 0.7906 | 0.7836 | 5,000 |
| Median | 0.7905 | 0.7825 | 5,000 |
| Random sample | 0.7889 | 0.7799 | 5,000 |
| KNN | 0.7905 | 0.7812 | 5,000 |
| MICE | 0.7916 | 0.7823 | 5,000 |
| Drop incomplete rows | 0.7835 | 0.7746 | 3,332 |

The differences between imputers are tiny (about ±0.001, just noise). But **dropping incomplete rows loses 33% of the data and gives the lowest AUC**.

## 🚨 Part B — Outliers
![Outliers before](images/10_outliers_boxplots_histograms_before.png)

All four columns have long tails: BMI from ~6 to ~85, blood pressure up to ~316, cholesterol from ~43 to ~646, glucose up to ~597. These look like measurement or entry errors, not real values.

### Finding outliers
![Z-score outliers](images/11_zscore_outliers.png)
![IQR fences](images/12_iqr_fences.png)

| Column | IQR lower fence | IQR upper fence |
|---|---|---|
| bmi | 13.72 | 37.12 |
| blood_pressure | 87.40 | 153.00 |
| cholesterol | 99.55 | 275.15 |
| glucose | 47.75 | 133.75 |

![Detection method comparison](images/13_outlier_detection_method_comparison.png)

| Method | Values flagged | Rows flagged | Rows lost if removed |
|---|---|---|---|
| Z-score (\|z\| > 3) | 237 | 227 | 4.5 % |
| **IQR (1.5×)** | 355 | 343 | 6.9 % |
| Percentile (1/99) | 308 | 296 | 5.9 % |

**Z-score** flags the fewest because the outliers raise the mean and standard deviation, which hides them (masking effect). **IQR** is not affected by this.
**Percentile** flags about 2% per column by design. Glucose is the exception (46 flags): 107 readings are exactly 60 (a floor in the data), so nothing is flagged below it.

### Removing vs capping (Winsorization)
Winsorizing at 1/99 fixes BMI (max 84.7 → 58.1) and cholesterol (646.1 → 287.8), but glucose (max 434.2) and blood pressure (max 254.8) are **still extreme**,
because more than 1% of their values are wrong. Capping at the **IQR fences** brings every column to a sensible range and keeps all rows.

![Before vs after treatment](images/14_outliers_before_vs_after_comparison.png)

After IQR removal or IQR-fence capping, skewness drops close to zero (max \|skew\| 0.10 and 0.30, vs 7.07 originally). Percentile removal and 1/99 capping barely help (6.94 and 6.40).

![AUC by outlier method](images/15_outlier_strategy_downstream_auc.png)

| Strategy | Rows kept | LogReg AUC | Random Forest AUC | Max \|skew\| |
|---|---|---|---|---|
| No treatment | 5,000 | 0.7836 | 0.7810 | 7.07 |
| Z-score removal | 4,773 | 0.8034 | 0.7759 | 0.23 |
| IQR removal | 4,657 | 0.7993 | 0.7782 | 0.10 |
| Percentile removal | 4,704 | 0.7942 | 0.7773 | 6.94 |
| Winsorize 1/99 | 5,000 | 0.7904 | 0.7806 | 6.40 |
| **Winsorize IQR fences** | **5,000** | **0.8029** | 0.7807 | 0.30 |

Logistic Regression gains about 0.02 AUC with a good treatment. Random Forest is not affected, as expected for tree models.
Z-score removal scores slightly higher (just noise) but drops 227 patients. **IQR winsorization gives almost the same gain while keeping all 5,000 rows.**

## ✅ Part C — Final Clean Dataset
**Order matters:** cap outliers **first**, then fill gaps, otherwise extreme values mislead KNN and MICE.

1. Cap `bmi`, `blood_pressure`, `cholesterol`, `glucose` at the IQR fences
2. Fill numeric gaps with **MICE**
3. Fill `gender` and `region` with the most common value
4. Check (0 missing, 5,000 rows) and save

![Final before vs after distributions](images/16_final_before_vs_after_distributions.png)

All four columns look bell-shaped with no extreme tails. Nothing was dropped.

![Correlation before vs after](images/17_correlation_before_vs_after.png)

Extreme values no longer dominate the correlation heatmap.

![Raw vs cleaned model results](images/18_raw_vs_cleaned_model_performance.png)

| Dataset version | LogReg AUC | Random Forest AUC | Rows |
|---|---|---|---|
| Raw, rows with missing values dropped | 0.7787 | 0.7752 | 3,332 |
| Raw, median fill, outliers kept | 0.7838 | 0.7829 | 5,000 |
| **Cleaned (this project)** | **0.8043** | 0.7824 | 5,000 |

---

## ✅ Main Findings
1. **MICE** fills gaps best (error about 12% lower than mean, median or KNN). Random sampling is the worst.
2. **Dropping incomplete rows** is the worst choice: 33% of data lost and the lowest AUC.
3. **Winsorization with IQR fences** is the best outlier method: skew 7.07 → 0.30, all 5,000 rows kept, and almost the same model gain as the best removal method.
4. Z-score is weakened by the masking effect, and 1/99 caps leave extreme glucose and blood pressure values.
5. Cleaning raised Logistic Regression ROC-AUC from **0.784 to 0.804**. Random Forest stayed at ~0.78 because trees handle dirty data.
6. The data is **ready for ML**: no missing values, all values inside the IQR fences, class balance unchanged. Drop `patient_id` before modelling (it is only an ID).

**Next steps:** train/test split → fit the fences and imputers on the training data only (in a Pipeline) → one-hot encoding → scaling → Logistic Regression → Random Forest / XGBoost → compare with ROC-AUC and F1.

## 🚀 How to Run
```bash
git clone https://github.com/<your-username>/patient-health-data-cleaning.git
cd patient-health-data-cleaning

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install pandas numpy matplotlib seaborn scikit-learn scipy jupyter
jupyter notebook Data_Cleaning_Missing_Values_and_Outliers.ipynb
```
Keep the raw file in `data/`. Running all cells creates `data/patient_health_records_cleaned.csv`.

## 🛠️ Tools Used
Python · pandas · NumPy · Matplotlib · Seaborn · SciPy · scikit-learn · Jupyter

## 📝 Assumptions and Limits
- The data is **synthetic**. The patterns look real, but they are not real medical results.
- IQR capping can cut real high readings (for example glucose above ~134). The BMI floor of 13.7 and glucose cap of 133.8 need a medical check. On real data, use medical limits or a wider multiplier.
- Fences and imputers for the final file were fitted on all rows, so the raw-vs-cleaned gain (0.784 → 0.804) is slightly optimistic. All AUCs are single-seed 5-fold CV.
- AUC differences between imputers are small (~0.001), so the masking test is the stronger evidence.
- Glucose has 107 readings exactly at 60 mg/dL (a floor in the data); these are left as they are.

## Author

**Pratik Patil**

GitHub: [@Pratik-Patil-AI](https://github.com/Pratik-Patil-AI)
