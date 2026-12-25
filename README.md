# Loan Approval Prediction

A Streamlit machine-learning project that takes applicant information from the user and predicts whether the loan will be approved or not.

## Model
- Random Forest Classifier
- Missing values handled with median/mode imputation
- Categorical values encoded with One-Hot Encoding
- Numeric values scaled with StandardScaler
- Stratified train/test split and 5-fold cross-validation

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

Dataset: https://raw.githubusercontent.com/dsrscientist/DSData/master/loan_prediction.csv
