import streamlit as st, pandas as pd, numpy as np, matplotlib.pyplot as plt, shap
from sklearn.model_selection import train_test_split as tts
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

st.set_page_config(page_title="Bank Churn Risk", layout="wide")

def features(d):
    X = d[["CreditScore","Age","Tenure","Balance","NumOfProducts","HasCrCard","IsActiveMember","EstimatedSalary"]].copy()
    X["Geography_Germany"] = (d.Geography == "Germany").astype(int)
    X["Geography_Spain"] = (d.Geography == "Spain").astype(int)
    X["Gender_Male"] = (d.Gender == "Male").astype(int)
    X["BalanceSalaryRatio"] = X.Balance / (X.EstimatedSalary + 1)
    X["ProductDensity"] = X.NumOfProducts / (X.Tenure + 1)
    X["EngagementProduct"] = X.IsActiveMember * X.NumOfProducts
    X["AgeTenure"] = X.Age * X.Tenure
    return X.astype(float)

@st.cache_resource(show_spinner="Training models...")
def train():
    d = pd.read_csv("European_Bank.csv").dropna()
    X, y = features(d), d.Exited
    Xtv, Xt, ytv, yt = tts(X, y, test_size=.2, stratify=y, random_state=42)
    Xf, Xv, yf, yv = tts(Xtv, ytv, test_size=.25, stratify=ytv, random_state=42)
    models = {"Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42)}
    rows, th, val = [], {}, {}
    for n, m in models.items():
        m.fit(Xf, yf)
        pv = m.predict_proba(Xv)[:, 1]
        th[n] = max(np.arange(.05, .95, .01), key=lambda t: f1_score(yv, pv >= t))
        val[n] = roc_auc_score(yv, pv)
        p = m.predict_proba(Xt)[:, 1]
        q = p >= th[n]
        rows.append([n, accuracy_score(yt, q), precision_score(yt, q), recall_score(yt, q), f1_score(yt, q), roc_auc_score(yt, p)])
    best = max(val, key=val.get)
    m = models[best]
    imp = permutation_importance(m, Xv, yv, scoring="roc_auc", n_repeats=5, random_state=42)
    table = pd.DataFrame(rows, columns=["Model","Accuracy","Precision","Recall","F1","ROC-AUC"]).set_index("Model")
    return m, best, th[best], table, pd.Series(imp.importances_mean, index=X.columns).sort_values(), Xf, m.predict_proba(Xt)[:, 1]

model, best, threshold, table, imp, Xf, probs = train()

def inputs():
    a, b, c = st.columns(3)
    r = dict(Geography=a.selectbox("Country", ["France","Germany","Spain"]),
        Gender=a.selectbox("Gender", ["Female","Male"]),
        Age=a.slider("Age", 18, 92, 40),
        CreditScore=a.slider("Credit score", 350, 850, 650),
        Tenure=b.slider("Tenure (years)", 0, 10, 5),
        NumOfProducts=b.slider("Number of products", 1, 4, 1),
        Balance=b.number_input("Balance", 0.0, value=75000.0),
        EstimatedSalary=c.number_input("Estimated salary", 0.0, value=100000.0),
        HasCrCard=int(c.checkbox("Has credit card", True)),
        IsActiveMember=int(c.checkbox("Active member", True)))
    return r

def risk(r):
    return model.predict_proba(features(pd.DataFrame([r])))[0, 1]

st.title("Bank Customer Churn Risk")
st.caption("MOUCHIKA S | Unified Mentor project")
t1, t2, t3 = st.tabs(["Risk calculator", "What-if", "Model insights"])

with t1:
    r = inputs()
    p = risk(r)
    st.metric("Churn probability", f"{p:.1%}")
    if p >= threshold:
        st.error("High risk of churn")
    else:
        st.success("Lower risk of churn")
    st.subheader("Why this score (SHAP)")
    row = features(pd.DataFrame([r]))
    sv = shap.TreeExplainer(model)(row)
    values = sv.values[0]
    if values.ndim == 2:
        values = values[:, 1]
    s = pd.Series(values, index=row.columns)
    s = s.reindex(s.abs().sort_values().index).tail(8)
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh(s.index, s.values, color=["#c0392b" if v > 0 else "#1f4e79" for v in s])
    ax.set_xlabel("Effect on risk (red raises, blue lowers)")
    st.pyplot(fig)

with t2:
    st.write("Change the customer from the first tab and compare the risk.")
    new = dict(r)
    new["NumOfProducts"] = st.slider("New number of products", 1, 4, r["NumOfProducts"])
    new["IsActiveMember"] = int(st.checkbox("New: active member", bool(r["IsActiveMember"])))
    new["Balance"] = st.number_input("New balance", 0.0, value=r["Balance"])
    q = risk(new)
    st.metric("New churn probability", f"{q:.1%}", f"{(q - p) * 100:+.1f} points", delta_color="inverse")
    st.caption("This shows the model's response, not proof of cause.")

with t3:
    st.subheader(f"Model comparison (selected: {best})")
    st.dataframe(table.style.format("{:.3f}"))
    st.subheader("Churn probability distribution (test customers)")
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.hist(probs, bins=20, color="#1f4e79")
    st.pyplot(fig)
    st.subheader("Feature importance")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(imp.index, imp.values, color="#1f4e79")
    st.pyplot(fig)
    st.subheader("Partial dependence")
    fig, ax = plt.subplots(1, 3, figsize=(10, 3))
    PartialDependenceDisplay.from_estimator(model, Xf, ["Age","NumOfProducts","Balance"], ax=ax)
    fig.tight_layout()
    st.pyplot(fig)
