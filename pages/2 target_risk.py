import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from utils.load_data import load_data
from utils.preprocess import preprocess_data
from utils.apply_filters import add_global_filters

# ===================== Load dataset =====================
df = preprocess_data(df=load_data(r"C:\myproject1\application_train.csv"))

st.set_page_config(page_title="Target & Risk Segmentation", layout="wide")
st.title(" Target & Risk Segmentation ")

# ===================== Sidebar Filters =====================
df_filtered = add_global_filters(df)

# ===================== KPIs =====================
total_defaults = df_filtered["TARGET"].sum()
default_rate = df_filtered["TARGET"].mean() * 100
default_by_gender = df_filtered.groupby("CODE_GENDER")["TARGET"].mean() * 100
default_by_education = df_filtered.groupby("NAME_EDUCATION_TYPE")["TARGET"].mean() * 100
default_by_family = df_filtered.groupby("NAME_FAMILY_STATUS")["TARGET"].mean() * 100
avg_income_def = df_filtered[df_filtered["TARGET"]==1]["AMT_INCOME_TOTAL"].mean()
avg_credit_def = df_filtered[df_filtered["TARGET"]==1]["AMT_CREDIT"].mean()
avg_annuity_def = df_filtered[df_filtered["TARGET"]==1]["AMT_ANNUITY"].mean()
avg_employment_def = df_filtered[df_filtered["TARGET"]==1]["DAYS_EMPLOYED"].abs().div(365).mean()
default_by_housing = df_filtered.groupby("HOUSETYPE_MODE")["TARGET"].mean() * 100

# --- Display KPIs in 2 rows ---
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("💔 Total Defaults", f"{total_defaults:,}")
col2.metric("💔 Default Rate", f"{default_rate:.2f}%")
col3.metric("👩 Default Rate by Gender (M/F)", f"{default_by_gender.to_dict()}")
col4.metric("🎓 Default Rate by Education", f"{default_by_education.to_dict()}")
col5.metric("👨‍👩‍👧 Default Rate by Family", f"{default_by_family.to_dict()}")

col6, col7, col8, col9, col10 = st.columns(5)
col6.metric("💵 Avg Income — Defaulters", f"${avg_income_def:,.0f}")
col7.metric("💳 Avg Credit — Defaulters", f"${avg_credit_def:,.0f}")
col8.metric("💰 Avg Annuity — Defaulters", f"${avg_annuity_def:,.0f}")
col9.metric("🕒 Avg Employment (Years) — Defaulters", f"{avg_employment_def:.1f}")
col10.metric("🏠 Default Rate by Housing", f"{default_by_housing.to_dict()}")

st.divider()

# ===================== Charts =====================
st.subheader("📊 Default Segmentation & Risk Patterns")

# --- Row 1: Counts & Default % by Gender ---
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Default vs Repaid Counts")
    fig, ax = plt.subplots()
    sns.countplot(x="TARGET", data=df_filtered, palette=["#FF69B4", "#FFC0CB"], ax=ax)
    ax.set_xticklabels(["Repaid (0)", "Default (1)"])
    st.pyplot(fig)

with col2:
    st.subheader("Default % by Gender 👩🧑")
    fig, ax = plt.subplots()
    default_by_gender.plot(kind="bar", color=["#FFB6C1", "#FF69B4"], ax=ax)
    ax.set_ylabel("Default %")
    st.pyplot(fig)

with col3:
    st.subheader("Default % by Education 🎓")
    fig, ax = plt.subplots(figsize=(6,4))
    default_by_education.sort_values(ascending=False).plot(kind="barh", color="#FF69B4", ax=ax)
    ax.set_xlabel("Default %")
    st.pyplot(fig)

# --- Row 2: Family & Housing ---
col4, col5 = st.columns(2)

with col4:
    st.subheader("Default % by Family Status 👨‍👩‍👧")
    fig, ax = plt.subplots(figsize=(6,4))
    default_by_family.sort_values(ascending=False).plot(kind="barh", color="#FFC0CB", ax=ax)
    ax.set_xlabel("Default %")
    st.pyplot(fig)

with col5:
    st.subheader("Default % by Housing 🏠")
    fig, ax = plt.subplots(figsize=(6,4))
    default_by_housing.sort_values(ascending=False).plot(kind="barh", color="#FF99CC", ax=ax)
    ax.set_xlabel("Default %")
    st.pyplot(fig)

# --- Row 3: Boxplots & Violin ---
col6, col7, col8 = st.columns(3)

with col6:
    st.subheader("Income by Target 💵")
    fig, ax = plt.subplots()
    sns.boxplot(x="TARGET", y="AMT_INCOME_TOTAL", data=df_filtered, palette=["#FF69B4", "#FFC0CB"], ax=ax)
    st.pyplot(fig)

with col7:
    st.subheader("Credit by Target 💳")
    fig, ax = plt.subplots()
    sns.boxplot(x="TARGET", y="AMT_CREDIT", data=df_filtered, palette=["#FF69B4", "#FFC0CB"], ax=ax)
    st.pyplot(fig)

with col8:
    st.subheader("Age vs Target 🎂")
    fig, ax = plt.subplots()
    sns.violinplot(x="TARGET", y="AGE_YEARS", data=df_filtered, palette=["#FF69B4", "#FFC0CB"], ax=ax)
    st.pyplot(fig)

# --- Row 4: Employment & Contract Type ---
col9, col10 = st.columns(2)

with col9:
    st.subheader("Employment Years by Target 🕒")
    fig, ax = plt.subplots(figsize=(6,4))
    sns.histplot(df_filtered, x="DAYS_EMPLOYED", hue="TARGET", multiple="stack",
                 bins=50, palette=["#FF69B4", "#FFC0CB"], ax=ax)
    ax.set_xlabel("Days Employed")
    st.pyplot(fig)

with col10:
    st.subheader("Contract Type vs Target 📄")
    fig, ax = plt.subplots(figsize=(6,4))
    contract_stack = pd.crosstab(df_filtered["NAME_CONTRACT_TYPE"], df_filtered["TARGET"])
    contract_stack.plot(kind="bar", stacked=True, color=["#FF69B4", "#FFC0CB"], ax=ax)
    ax.set_ylabel("Count")
    st.pyplot(fig)

st.divider()

# ===================== Narrative =====================
st.subheader("💡 Insights & Hypotheses")
st.markdown(f"""
- **High-Risk Segments:** Defaults are highest among applicants with lower income, credit > median, certain education types (e.g., lower secondary) and family statuses (e.g., single / widowed).  
- **Low-Risk Segments:** Married, higher education, and stable housing types have lower default rates.  
- **Hypotheses:** Low income + high loan-to-income ratio (LTI) drives defaults; younger (<25) and older (>60) age groups show slightly higher default probability.  
- **Gender Patterns:** Slightly higher default % among males in some segments, may influence targeted risk strategies.  
""")
