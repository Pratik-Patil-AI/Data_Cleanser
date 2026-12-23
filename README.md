# 🏥 Data Cleaning: Patient Health Records

Handling missing values and outliers in a patient health dataset, to prepare it for predicting **disease risk**.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![pandas](https://img.shields.io/badge/pandas-2.x-150458)

## 🎯 Goal
Load the data, find missing values and extreme readings, fix them and save a clean dataset.
The target is `disease_risk` (1 = high risk, 0 = low risk), a binary classification problem.

## 📁 Project Structure
```
├── Data_Cleaning.ipynb
├── README.md
├── requirements.txt
├── data/
│   ├── patient_health_records.csv
│   └── patient_health_records_cleaned.csv
└── images/
```

## 🗂️ Dataset
A **synthetic** dataset with 5,000 rows and 9 columns. No real personal data is used.

| Group | Columns |
|---|---|
| Patient details | patient_id, age, gender, region |
| Health readings | bmi, blood_pressure, cholesterol, glucose |
| Target | disease_risk |

## 🧩 Missing Values
![Missing values](images/01_missing_values.png)

| Column | Missing | Fix |
|---|---|---|
| glucose | 494 (9.88%) | Median |
| cholesterol | 461 (9.22%) | Median |
| bmi | 369 (7.38%) | Median |
| region | 274 (5.48%) | Mode |
| age | 191 (3.82%) | Median |
| gender | 151 (3.02%) | Mode |

There are no duplicate rows.

## 🚨 Outliers
![Outliers before](images/02_outliers_before.png)

Outliers were found with the **IQR method** (1.5 × IQR), after filling missing values.

| Column | Outliers |
|---|---|
| bmi | 95 |
| blood_pressure | 97 |
| cholesterol | 124 |
| glucose | 107 |

Values outside the limits were **capped** at the limits, so no rows were removed.

![Outliers after](images/03_outliers_after.png)

## 📊 Visualisation
![Disease risk count](images/04_disease_risk_count.png)

About **27.5%** of patients are high risk, so the classes are imbalanced.

![Correlation heatmap](images/05_correlation_heatmap.png)

`age` has the strongest correlation with `disease_risk` (0.40), followed by `blood_pressure` (0.32).
The heatmap uses the data after cleaning.

## ✅ Summary
- Missing values filled with median (numbers) and mode (text).
- Outliers capped using IQR.
- All 5,000 patients kept, and the result saved as `patient_health_records_cleaned.csv`.

**Note:** medians and limits were calculated on all rows. For modelling, calculate them on the training data only.

## 🚀 How to Run
```bash
pip install -r requirements.txt
jupyter notebook Data_Cleaning.ipynb
```
Before running, change the CSV path in the notebook to `data/patient_health_records.csv`.

## 🛠️ Tools Used
Python · pandas · NumPy · Matplotlib · Seaborn · Jupyter

## Author
**Pratik Patil** · GitHub: [@Pratik-Patil-AI](https://github.com/Pratik-Patil-AI)
