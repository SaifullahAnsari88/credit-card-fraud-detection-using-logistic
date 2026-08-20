import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
st.set_page_config(page_title="Credit Risk Prediction",page_icon="🏦")
F=["Income","Credit_Score","Debt_To_Income","Loan_Amount","Employment_Years"]
@st.cache_resource
def get_model():
    r=np.random.default_rng(42); n=800; d=pd.DataFrame({"Income":r.normal(65000,25000,n).clip(10000),"Credit_Score":r.normal(680,90,n).clip(300,900),"Debt_To_Income":r.uniform(.05,.8,n),"Loan_Amount":r.normal(250000,120000,n).clip(10000),"Employment_Years":r.integers(0,35,n)}); d["High_Risk"]=(d.Debt_To_Income*4-d.Credit_Score/500-d.Income/200000+d.Loan_Amount/500000+r.normal(0,.6,n)>1.1).astype(int); xt,xv,yt,yv=train_test_split(d[F],d.High_Risk,test_size=.2,random_state=42); return LogisticRegression(max_iter=1000).fit(xt,yt)
st.title("🏦 Credit Risk Prediction"); st.warning("Demo mode: no credit-risk dataset is available; synthetic data is used."); m=get_model()
with st.form("risk"):
    x={"Income":st.number_input("Annual income",0.0,1_000_000.0,65000.0),"Credit_Score":st.number_input("Credit score",300,900,680),"Debt_To_Income":st.slider("Debt-to-income ratio",0.0,1.0,.3),"Loan_Amount":st.number_input("Loan amount",0.0,5_000_000.0,250000.0),"Employment_Years":st.number_input("Employment years",0,50,5)}; submit=st.form_submit_button("Assess credit risk")
if submit: st.error("HIGH CREDIT RISK") if m.predict(pd.DataFrame([x]))[0] else st.success("LOWER CREDIT RISK")
