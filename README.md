# Data_Cleanser
Cleans a noisy 5,000-patient health dataset for disease risk prediction. Compares mean/median, KNN and MICE imputation, and Z-score, IQR and percentile outlier detection with Winsorization. MICE and IQR capping worked best, raising Logistic Regression AUC from 0.784 to 0.804. Python, pandas, scikit-learn.
