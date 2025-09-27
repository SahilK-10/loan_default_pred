import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

# ------------------------------
# 1. Load and prepare the data
# ------------------------------
df = pd.read_csv("Loandata.csv")

# Define feature columns explicitly
feature_cols = [
    "credit_lines_outstanding",
    "loan_amt_outstanding",
    "total_debt_outstanding",
    "income",
    "years_employed",
    "fico_score"
]

# Drop rows with missing values in relevant columns (optional but recommended)
df = df.dropna(subset=feature_cols + ['default'])

# Separate features and target
X = df[feature_cols]
y = df["default"]

# ------------------------------
# 2. Scale the features
# ------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------------------------
# 3. Train/Test Split and Model Training
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

# ------------------------------
# 4. Define Expected Loss Prediction Function
# ------------------------------
def predict_expected_loss(credit_lines_outstanding, loan_amt_outstanding, total_debt_outstanding,
                          income, years_employed, fico_score, recovery_rate=0.10):
    input_data = pd.DataFrame([[
        credit_lines_outstanding,
        loan_amt_outstanding,
        total_debt_outstanding,
        income,
        years_employed,
        fico_score
    ]], columns=feature_cols)
    
    input_scaled = scaler.transform(input_data)
    pd_val = model.predict_proba(input_scaled)[0][1]
    expected_loss = pd_val * (1 - recovery_rate) * loan_amt_outstanding
    
    return {
        "Probability of Default": round(pd_val, 4),
        "Expected Loss ($)": round(expected_loss, 2)
    }

# ------------------------------
# 5. Example Usage
# ------------------------------
result = predict_expected_loss(
    credit_lines_outstanding=3,
    loan_amt_outstanding=5000,
    total_debt_outstanding=7000,
    income=22150,
    years_employed=3,
    fico_score=590
)

print(result)

# ------------------------------
# 6. (Optional) Evaluate the Model
# ------------------------------
y_pred_probs = model.predict_proba(X_test)[:, 1]
roc_score = roc_auc_score(y_test, y_pred_probs)
print("ROC-AUC Score:", round(roc_score, 4))
