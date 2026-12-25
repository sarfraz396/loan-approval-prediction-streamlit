import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_URL = "https://raw.githubusercontent.com/dsrscientist/DSData/master/loan_prediction.csv"

st.set_page_config(page_title="Loan Approval Prediction", page_icon="🏦", layout="wide")
st.markdown("""
<style>
.stApp{background:linear-gradient(135deg,#071a33 0%,#0b3b6e 45%,#0e7490 100%)}
h1{color:#ffffff!important;text-align:center;font-size:3rem!important}
.subtitle{text-align:center;color:#dbeafe;font-size:1.15rem;margin-bottom:1.5rem}
label p{color:#ffffff!important;font-weight:700!important;font-size:1.05rem!important}
input{color:#000!important;font-weight:700!important;background:#fff!important}
div[data-baseweb="select"]>div{background:#fff!important;color:#000!important;font-weight:700!important}
.result{padding:1.4rem;border-radius:18px;text-align:center;font-size:2rem;font-weight:800;margin:1rem 0}
.approved{background:#dcfce7;color:#166534;border:3px solid #22c55e}
.rejected{background:#fee2e2;color:#991b1b;border:3px solid #ef4444}
.metric{background:#ffffff;border:2px solid #22d3ee;border-radius:16px;padding:1rem;text-align:center;color:#073b7a;font-weight:700}
.section{background:linear-gradient(90deg,#0891b2,#2563eb);color:#fff;border-radius:14px;padding:.8rem 1rem;font-size:1.5rem;font-weight:800;margin:1.4rem 0 1rem}
.info-table{width:100%;border-collapse:collapse;background:#fff;border:2px solid #bfdbfe;border-radius:14px;overflow:hidden}
.info-table th{background:#dbeafe;color:#073b7a;text-align:left;padding:.7rem;border:1px solid #bfdbfe}
.info-table td{color:#000;font-weight:700;padding:.7rem;border:1px solid #bfdbfe}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def train_model():
    df = pd.read_csv(DATA_URL)
    X = df.drop(columns=["Loan_ID", "Loan_Status"])
    y = (df["Loan_Status"] == "Y").astype(int)
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    preprocess = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    model = Pipeline([
        ("preprocess", preprocess),
        ("classifier", RandomForestClassifier(n_estimators=200, max_depth=3, max_features="sqrt", min_samples_leaf=1, random_state=42)),
    ])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model.fit(X_train, y_train)
    test_accuracy = accuracy_score(y_test, model.predict(X_test)) * 100
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_accuracy = cross_val_score(model, X, y, cv=cv, scoring="accuracy").mean() * 100
    return model, test_accuracy, cv_accuracy, len(df)

model, test_accuracy, cv_accuracy, rows = train_model()

st.title("🏦 Loan Approval Prediction")
st.markdown('<div class="subtitle">Apni maloomat enter karein aur check karein ke loan approve hoga ya nahi</div>', unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
c1.markdown(f'<div class="metric">Test Accuracy<br><span style="font-size:1.7rem">{test_accuracy:.2f}%</span></div>', unsafe_allow_html=True)
c2.markdown(f'<div class="metric">Cross-Validation Accuracy<br><span style="font-size:1.7rem">{cv_accuracy:.2f}%</span></div>', unsafe_allow_html=True)
c3.markdown(f'<div class="metric">Training Records<br><span style="font-size:1.7rem">{rows}</span></div>', unsafe_allow_html=True)

st.markdown('<div class="section">👤 Applicant Information</div>', unsafe_allow_html=True)
user_name = st.text_input("Your Name", value="", placeholder="Apna naam likhein")
st.markdown('<div style="background:#fef3c7;color:#92400e;border:2px solid #f59e0b;border-radius:14px;padding:1rem;font-weight:800;text-align:center;margin:1rem 0">📌 Note: Loan approval mostly depends on Credit History. Good credit history se approval ke chances zyada hote hain.</div>', unsafe_allow_html=True)
left, right = st.columns(2)
with left:
    gender = st.selectbox("Gender", ["Male", "Female"])
    married = st.selectbox("Married", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Self Employed", ["No", "Yes"])
    property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
with right:
    applicant_income = st.number_input("Applicant Income", min_value=0, value=5000, step=100)
    coapplicant_income = st.number_input("Coapplicant Income", min_value=0, value=0, step=100)
    loan_amount = st.number_input("Loan Amount (in thousands)", min_value=0, value=150, step=10)
    loan_term = st.number_input("Loan Amount Term (months)", min_value=0, value=360, step=12)
    credit_history = st.selectbox("Credit History", [1.0, 0.0], format_func=lambda x: "Good (1.0)" if x == 1.0 else "Bad (0.0)")

user_data = pd.DataFrame([{
    "Gender": gender, "Married": married, "Dependents": dependents,
    "Education": education, "Self_Employed": self_employed,
    "ApplicantIncome": applicant_income, "CoapplicantIncome": coapplicant_income,
    "LoanAmount": loan_amount, "Loan_Amount_Term": loan_term,
    "Credit_History": credit_history, "Property_Area": property_area,
}])

st.markdown('<div class="section">📋 Your Entered Information</div>', unsafe_allow_html=True)
entered = [
    ("Name", user_name if user_name else "Not entered"), ("Gender", gender), ("Married", married), ("Dependents", dependents),
    ("Education", education), ("Self Employed", self_employed),
    ("Property Area", property_area), ("Applicant Income", applicant_income),
    ("Coapplicant Income", coapplicant_income),
    ("Loan Amount (in thousands)", loan_amount),
    ("Loan Amount Term (months)", loan_term),
    ("Credit History", "Good (1.0)" if credit_history == 1.0 else "Bad (0.0)"),
]
rows_html = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in entered)
st.markdown(f'<table class="info-table">{rows_html}</table>', unsafe_allow_html=True)
st.write("")

if st.button("Check Loan Approval", type="primary", use_container_width=True):
    prediction = int(model.predict(user_data)[0])
    probability = float(model.predict_proba(user_data)[0][prediction] * 100)
    if prediction == 1:
        st.markdown(f'<div class="result approved">✅ {user_name + ", " if user_name else ""}Loan Approved</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="result rejected">❌ {user_name + ", " if user_name else ""}Loan Not Approved</div>', unsafe_allow_html=True)
    st.markdown(f"<h3 style='text-align:center;color:#ffffff'>Prediction Confidence: {probability:.2f}%</h3>", unsafe_allow_html=True)

st.markdown('<p style="color:#dbeafe;font-weight:600;text-align:center">Model: Random Forest Classifier | Dataset: Loan Prediction Dataset | Ye prediction sirf educational/demo purpose ke liye hai.</p>', unsafe_allow_html=True)
