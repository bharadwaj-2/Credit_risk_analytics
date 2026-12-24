"""Fit Platt calibration on half of the notebook's test split; report on the other half."""
import json, joblib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import brier_score_loss, classification_report

d = pd.read_csv("Datasets/customers.csv").merge(pd.read_csv("Datasets/loans.csv"), on="cust_id")
d = d.merge(pd.read_csv("Datasets/bureau_data.csv"), on="cust_id")
d["residence_type"] = d["residence_type"].fillna(d["residence_type"].mode()[0])
d = d[d.processing_fee < d.loan_amount * 0.4].copy()
d["loan_purpose"] = d["loan_purpose"].replace("Personaal", "Personal")

model = joblib.load("Risk_Modelling_Results/lightgbm.joblib")
scale = joblib.load("Risk_Modelling_Results/scale.joblib")
X = pd.get_dummies(d[list(scale.feature_names_in_) + ["loan_purpose", "residence_type", "loan_type"]],
                   columns=["loan_purpose", "residence_type", "loan_type"], drop_first=True)
y = d["default"].astype(int)
X[list(scale.feature_names_in_)] = scale.transform(X[list(scale.feature_names_in_)])
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(classification_report(y_test, model.predict(X_test)))

Xc, Xe, yc, ye = train_test_split(X_test, y_test, test_size=0.5, stratify=y_test, random_state=0)
score = lambda A: model.predict(A, raw_score=True).reshape(-1, 1)
cal = LogisticRegression(C=1e6).fit(score(Xc), yc)
p = cal.predict_proba(score(Xe))[:, 1]
print("Brier raw/calibrated:", brier_score_loss(ye, model.predict_proba(Xe)[:, 1]), brier_score_loss(ye, p))

tier = pd.cut(p, [0, .05, .20, 1.01], right=False, labels=["Low", "Medium", "High"])
t = pd.DataFrame({"tier": tier, "p": p, "y": ye.values}).groupby("tier", observed=False).agg(
    n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"), defaults=("y", "sum"))
print(t)
json.dump({"slope": float(cal.coef_[0, 0]), "intercept": float(cal.intercept_[0])},
          open("Risk_Modelling_Results/calibration.json", "w"))
