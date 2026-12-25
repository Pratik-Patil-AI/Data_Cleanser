# 🏥 Data Cleaning: Patient Health Records

Handling missing values and outliers in a patient health dataset, to prepare it for predicting **disease risk**.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![pandas](https://img.shields.io/badge/pandas-2.x-150458) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E)

## 🎯 Goal
Load the data, find missing values and extreme readings, fix them and save a clean dataset.
The target is `disease_risk` (1 = high risk, 0 = low risk), a binary classification problem.

## 📁 Project Structure
```
├── Data_Cleaning.ipynb
├── README.md
├── Theory.pdf
├── requirements.txt
├── data/
│   ├── patient_health_records.csv
│   └── patient_health_records_cleaned.csv
└── images/
```

## 🗂️ Dataset
A **synthetic** dataset with 5,000 rows and 9 columns. No real personal data is used. There are no duplicate rows.

| Group | Columns |
|---|---|
| Patient details | patient_id, age, gender, region |
| Health readings | bmi, blood_pressure, cholesterol, glucose |
| Target | disease_risk |

## 🧩 Part A: Missing Values
![Missing values](images/01_missing_values.png)

| Column | Missing | Final fix |
|---|---|---|
| glucose | 494 (9.88%) | Median |
| cholesterol | 461 (9.22%) | Median |
| bmi | 369 (7.38%) | Median |
| region | 274 (5.48%) | Mode |
| age | 191 (3.82%) | Median |
| gender | 151 (3.02%) | Mode |

**Techniques tried:** Simple Imputer (mean, median, most frequent), Missing Indicator + Random Sample, KNN and MICE.

![Random sample imputation](images/02_random_sample_age.png)

Random sample imputation keeps the shape of the `age` distribution.

![Imputation comparison](images/03_imputation_std_comparison.png)

Random sample stays closest to the original spread for age, cholesterol and glucose. Median is used in the final data because it is simple and not affected by outliers.

## 🚨 Part B: Outliers
![Outliers before](images/04_outliers_before.png)

| Column | Z-score | IQR | Percentile (1-99) | Winsorization (5-95) |
|---|---|---|---|---|
| bmi | 53 | 95 | 73 | 482 |
| blood_pressure | 70 | 97 | 100 | 499 |
| cholesterol | 47 | 124 | 100 | 500 |
| glucose | 74 | 107 | 50 | 496 |

| Method | Rows left |
|---|---|
| Z-score | 4766 |
| IQR | 4592 |
| Percentile | 4690 |
| Winsorization | 5000 |

![Rows left](images/05_outlier_rows_left.png)

## ✅ Part C: Final Clean Data
Values outside the **IQR limits** were capped at the limits, so no rows were removed.

![Outliers after](images/06_outliers_after.png)

![Disease risk count](images/07_disease_risk_count.png)

About **27.5%** of patients are high risk, so the classes are imbalanced.

![Correlation heatmap](images/08_correlation_heatmap.png)

`age` has the strongest correlation with `disease_risk` (0.40), followed by `blood_pressure` (0.32).
The heatmap uses the data after cleaning.

## 📝 Summary
- Missing values filled with median (numbers) and mode (text).
- Outliers capped using IQR limits.
- All 5,000 patients kept, and the result saved as `patient_health_records_cleaned.csv`.

**Note:** medians and limits were calculated on all rows. For modelling, calculate them on the training data only.

## 🚀 How to Run
```bash
pip install -r requirements.txt
jupyter notebook Data_Cleaning.ipynb
```
Before running, change the CSV path in the notebook to `data/patient_health_records.csv`,
and the save path to `data/patient_health_records_cleaned.csv`.

## 🛠️ Tools Used
Python · pandas · NumPy · Matplotlib · Seaborn · scikit-learn · Jupyter

## Author
**Pratik Patil** · GitHub: [@Pratik-Patil-AI](https://github.com/Pratik-Patil-AI)
