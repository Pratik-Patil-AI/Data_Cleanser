# 🏥 Data Cleaning — Patient Health Records Project

Fixing missing values and outliers in a patient health dataset,
to make it **ready for a machine learning model that predicts disease risk**.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![pandas](https://img.shields.io/badge/pandas-2.x-150458) ![Status](https://img.shields.io/badge/status-complete-brightgreen)

## 🎯 Goal
You are a **Data Analyst** at a healthcare company. The task is to load the patient data, find the missing values and wrong readings,
fix them, and prepare the data to predict **disease risk** (is the patient at high risk?).

**ML problem:** supervised **binary classification**. `disease_risk = 1` means high risk, `0` means low risk.

## 📁 Project Structure
```
├── Data_Cleaning_Missing_Values_and_Outliers.ipynb   # Main notebook (Parts A to C)
├── README.md
├── requirements.txt
├── data/
│   ├── patient_health_records.csv                     # Raw data (5,000 rows, 9 columns, has problems)
│   └── patient_health_records_cleaned.csv            # Clean data (5,000 rows, 9 columns)
└── images/                                           # All charts used in this README
```

## 🗂️ Dataset
`data/patient_health_records.csv` is a **synthetic** dataset made to look like real patient health data
(5,000 patients, about 27.5% high risk). It has real-life problems on purpose, so the cleaning work is meaningful:
missing values in 6 columns and wrong readings (outliers) in 4 columns.
No real personal data is used.

| Group | Columns |
|---|---|
| Patient details | patient_id, age, gender, region |
| Health readings | bmi, blood_pressure, cholesterol, glucose |
| Target | **disease_risk** (1 = high risk, 0 = low risk) |

## 🧭 What the Notebook Covers
| Part | Tasks |
|---|---|
| **1 – Load data** | Load the CSV file · `head`, `info`, `describe` |
| **A – Missing values** | Find missing values · check if they are random · mean, median, most frequent, random sample, KNN and MICE · masking test |
| **B – Outliers** | Z-score, IQR and percentile methods · remove outliers · winsorization (capping) · compare before and after |
| **C – Final dataset** | Build the clean data · check it · save it · summary |

---

## 🧩 Part A — Missing Values
![Missing values](images/01_missing_values.png)

6 columns had missing values (up to **9.88%** in `glucose`). No column is above 10%, so we keep all of them.
The gaps are **not random**: BMI is missing more for age 60+, cholesterol more in the East, and glucose more when BMI is under 25.

| Problem | Fix |
|---|---|
| Missing `gender` and `region` | Filled with the most common value |
| Missing `age`, `bmi`, `cholesterol`, `glucose` | Filled with MICE (best method in the masking test) |
| Dropping rows with missing values | Not used (loses about 33% of the data, 5,000 → 3,332 rows) |

![Imputation comparison](images/02_imputation_comparison.png)

We cannot check filled values in the real data, so we did a **masking test**: hide 10% of known values, fill them, and measure the error.
**MICE** had the lowest error (average normalised RMSE **0.878**), about 12% lower than mean, median or KNN (about 0.998).
Random sampling was the worst (1.40).

## 🚨 Part B — Outliers
![Outlier boxplots](images/03_outlier_boxplots.png)

`bmi`, `blood_pressure`, `cholesterol` and `glucose` all have extreme values
(BMI up to 84.7, blood pressure up to 315.9, cholesterol up to 646.1, glucose up to 597.4). These look like entry or measurement errors.

| Method | Values flagged | Rows flagged |
|---|---|---|
| Z-score (\|z\| > 3) | 237 | 227 (4.5%) |
| IQR (1.5×) | 355 | 343 (6.9%) |
| Percentile (1 / 99) | 308 | 296 (5.9%) |

- **Z-score** flags the fewest, because outliers raise the mean and std and hide themselves.
- **IQR** is not affected by this, so it flags the most.
- Removing rows loses 4.5% to 6.9% of the patients. In healthcare an extreme reading can be a real, very sick patient.

**Winsorization** (capping) keeps all rows. A 1/99 cap leaves extreme glucose and blood pressure values, because more than 1% of them are wrong.
Capping at the **IQR fences** works best:

| Column | Lower fence | Upper fence |
|---|---|---|
| bmi | 13.72 | 37.12 |
| blood_pressure | 87.40 | 153.00 |
| cholesterol | 99.55 | 275.15 |
| glucose | 47.75 | 133.75 |

![Before and after outlier treatment](images/04_before_after_boxplots.png)

IQR capping brings the skewness close to zero (max \|skew\| 7.07 → 0.30) and keeps all 5,000 patients.

## ✅ Part C — Final Clean Dataset
**Order matters:** handle outliers **first**, then fill missing values. Otherwise extreme values mislead KNN and MICE.

1. Cap the 4 health columns at the IQR fences
2. Fill numeric gaps with MICE
3. Fill `gender` and `region` with the most common value
4. Check and save `data/patient_health_records_cleaned.csv`

![Before and after cleaning](images/05_before_after_histograms.png)

After cleaning there are no missing values, no extreme tails, and all 5,000 patients are kept.

---

## ✅ Main Findings
1. **MICE** is the best way to fill the numeric gaps, because the gaps depend on other columns.
2. **Winsorization with IQR fences** protects the data best: no skew and no lost patients.
3. Z-score misses outliers (masking effect), and 1/99 caps leave extreme glucose and blood pressure values.
4. ⚠️ **Data leakage:** the fences and MICE were fitted on all rows. In a real project, fit them on the **training data only**.
5. The data is **ready for ML**: no missing values, no extreme tails, no lost rows. Before modelling, drop `patient_id` (ID column).

**Next steps:** train/test split → fit caps and imputers on train only (in a Pipeline) → one-hot encoding → scaling → Logistic Regression → Random Forest → compare with F1 and ROC-AUC. Also check the capped values against medical guidelines.

## 🚀 How to Run
```bash
git clone https://github.com/<your-username>/patient-health-data-cleaning.git
cd patient-health-data-cleaning

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
jupyter notebook Data_Cleaning_Missing_Values_and_Outliers.ipynb
```

## 🛠️ Tools Used
Python · pandas · NumPy · Matplotlib · Seaborn · scikit-learn · Jupyter

## 📝 Assumptions
- The data is **synthetic**. The patterns look real, but they are not real medical results.
- IQR capping can cut some real high values (for example glucose above about 134). Confirm the limits with medical guidelines.
- The IQR fences use the standard 1.5× multiplier. A wider multiplier (for example 3×) is safer on real data.

## Author

**Pratik Patil**

GitHub: [@Pratik-Patil-AI](https://github.com/Pratik-Patil-AI)
