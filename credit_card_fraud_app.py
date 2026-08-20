import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
st.set_page_config(page_title="Credit Card Fraud Detection",page_icon="💳")
F=["Transaction_Amount","Transaction_Hour","Transactions_24h","Distance_From_Home","Card_Age_Days"]
@st.cache_resource
def get_model():
    r=np.random.default_rng(42); n=1500; d=pd.DataFrame({"Transaction_Amount":r.exponential(150,n),"Transaction_Hour":r.integers(0,24,n),"Transactions_24h":r.integers(1,25,n),"Distance_From_Home":r.exponential(25,n),"Card_Age_Days":r.integers(1,4000,n)}); d["Fraud"]=(d.Transaction_Amount/700+d.Transactions_24h/15+d.Distance_From_Home/100-d.Card_Age_Days/3000+r.normal(0,.8,n)>1.8).astype(int); xt,xv,yt,yv=train_test_split(d[F],d.Fraud,test_size=.2,random_state=42,stratify=d.Fraud); return LogisticRegression(max_iter=1000,class_weight="balanced").fit(xt,yt)
st.title("💳 Credit Card Fraud Detection"); st.warning("Demo mode: `credit_card_fraud.csv` is empty; synthetic, non-production data is used."); m=get_model()
with st.form("fraud"):
    x={"Transaction_Amount":st.number_input("Transaction amount",0.0,1_000_000.0,100.0),"Transaction_Hour":st.number_input("Transaction hour (0–23)",0,23,12),"Transactions_24h":st.number_input("Transactions in last 24 h",1,100,2),"Distance_From_Home":st.number_input("Distance from home (km)",0.0,10000.0,5.0),"Card_Age_Days":st.number_input("Card age (days)",0,10000,500)}; submit=st.form_submit_button("Check transaction")
if submit: st.error("⚠️ POSSIBLE FRAUD — verify this transaction.") if m.predict(pd.DataFrame([x]))[0] else st.success("No fraud signal from this demo model.")
