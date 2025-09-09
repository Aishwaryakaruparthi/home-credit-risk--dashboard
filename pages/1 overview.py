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

st.set_page_config(page_title="Portfolio Risk Dashboard", layout="wide")
st.title(" Portfolio Risk Overview ")

# ===================== Sidebar Filters =====================
df_filtered = add_global_filters(df)

# ===================== KPIs =====================
total_applicants = df_filtered["SK_ID_CURR"].nunique()
default_rate = df_filtered["TARGET"].mean() * 100
repaid_rate = (1 - df_filtered["TARGET"].mean()) * 100
total_features = df.shape[1]
avg_missing_pct = df_filtered.isnull().mean().mean() * 100
num_features = df.select_dtypes(include=[np.number]).shape[1]
cat_features = df.select_dtypes(include=["object"]).shape[1]
median_age = df_filtered["AGE_YEARS"].median()
median_income = df_filtered["AMT_INCOME_TOTAL"].median()
avg_credit = df_filtered["AMT_CREDIT"].mean()

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("👩‍💼 Total Applicants", f"{total_applicants:,}", help="Unique applicants in filtered data")
col2.metric("💔 Default Rate", f"{default_rate:.2f}%", help="Percentage of applicants who defaulted")
col3.metric("💖 Repaid Rate", f"{repaid_rate:.2f}%", help="Percentage of applicants who repaid")
col4.metric("📊 Total Features", total_features, help="Number of columns in dataset")
col5.metric("🌸 Avg Missing per Feature", f"{avg_missing_pct:.2f}%", help="Average missing % per feature")

col6, col7, col8, col9, col10 = st.columns(5)
col6.metric("🔢 Numerical Features", num_features)
col7.metric("🔠 Categorical Features", cat_features)
col8.metric("🎂 Median Age", f"{median_age} yrs")
col9.metric("💵 Median Annual Income", f"${median_income:,.0f}")
col10.metric("💳 Avg Credit Amount", f"${avg_credit:,.0f}")

st.divider()

# ===================== Charts =====================
st.subheader("📊 Key Distributions (Filtered Data)")

# --- Row 1: Age / Income / Credit Histograms ---
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Age Distribution")
    fig, ax = plt.subplots()
    sns.histplot(df_filtered["AGE_YEARS"], bins=40, kde=True, ax=ax, color="#FFB6C1")
    ax.set_title("Distribution of Ages")
    st.pyplot(fig)

with col2:
    st.subheader("Income Distribution 💵")
    fig, ax = plt.subplots()
    sns.histplot(df_filtered["AMT_INCOME_TOTAL"], bins=50, ax=ax, color="#FF69B4")
    ax.set_title("Annual Income")
    st.pyplot(fig)
    
    st.subheader("Income Distribution (Log Scale)")
    fig, ax = plt.subplots()
    sns.histplot(np.log1p(df_filtered["AMT_INCOME_TOTAL"]), bins=50, ax=ax, color="#FF99CC")
    ax.set_title("Log-Scaled Income")
    st.pyplot(fig)

with col3:
    st.subheader("Credit Distribution 💳")
    fig, ax = plt.subplots()
    sns.histplot(df_filtered["AMT_CREDIT"], bins=50, ax=ax, color="#FFC0CB")
    ax.set_title("Credit Amount")
    st.pyplot(fig)
    
    st.subheader("Credit Distribution (Log Scale)")
    fig, ax = plt.subplots()
    sns.histplot(np.log1p(df_filtered["AMT_CREDIT"]), bins=50, ax=ax, color="#FF66B2")
    ax.set_title("Log-Scaled Credit")
    st.pyplot(fig)

# --- Row 2: Boxplots for Income & Credit ---
col4, col5 = st.columns(2)

with col4:
    st.subheader("Income Boxplot 💵")
    fig, ax = plt.subplots()
    sns.boxplot(x="AMT_INCOME_TOTAL", data=df_filtered, ax=ax, color="#FFB6C1")
    st.pyplot(fig)

with col5:
    st.subheader("Credit Boxplot 💳")
    fig, ax = plt.subplots()
    sns.boxplot(x="AMT_CREDIT", data=df_filtered, ax=ax, color="#FF69B4")
    st.pyplot(fig)

# --- Row 3: Target Pie + Missing Values ---
col6, col7 = st.columns(2)

with col6:
    st.subheader("Repaid vs Default")
    fig, ax = plt.subplots()
    df_filtered["TARGET"].value_counts().plot(
        kind="pie", autopct="%1.1f%%", startangle=90,
        labels=["Repaid (0)", "Default (1)"],
        colors=["#FF69B4", "#FFC0CB"], ax=ax
    )
    ax.set_ylabel("")
    st.pyplot(fig)

with col7:
    st.subheader("Top 20 Missing Features")
    missing = df_filtered.isnull().mean().sort_values(ascending=False).head(20) * 100
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.barplot(x=missing.values, y=missing.index, ax=ax, palette="pink")
    ax.set_xlabel("Missing %")
    st.pyplot(fig)

# --- Row 4: Gender / Family / Education ---
col8, col9, col10 = st.columns(3)

with col8:
    st.subheader("Gender Distribution 👩🧑")
    fig, ax = plt.subplots()
    sns.countplot(x="CODE_GENDER", data=df_filtered, ax=ax,
                  palette={"M": "#FF69B4", "F": "#FFC0CB", "Other": "#FFB6C1"})
    st.pyplot(fig)

with col9:
    st.subheader("Family Status 👨‍👩‍👧‍👦")
    fig, ax = plt.subplots()
    sns.countplot(y="NAME_FAMILY_STATUS", data=df_filtered,
                  order=df_filtered["NAME_FAMILY_STATUS"].value_counts().index,
                  palette="pastel", ax=ax)
    st.pyplot(fig)

with col10:
    st.subheader("Education 🎓")
    fig, ax = plt.subplots()
    pink_palette = ["#FFB6C1", "#FF69B4", "#FFC0CB", "#FF99CC", "#FF66B2"]
    sns.countplot(
        y="NAME_EDUCATION_TYPE",
        data=df_filtered,
        order=df_filtered["NAME_EDUCATION_TYPE"].value_counts().index,
        palette=pink_palette,
        ax=ax
    )
    st.pyplot(fig)

st.divider()

# ===================== Narrative =====================
st.subheader("💡 Insights & Red Flags")
st.markdown(f"""
- **Repaid vs Defaults:** {repaid_rate:.1f}% repaid vs {default_rate:.1f}% defaults — moderate risk overall.  
- **Income & Credit:** Highly right-skewed; log-scaled plots reveal central tendencies better.  
- **Age:** Most borrowers are 30–50 yrs; higher risk at extremes (<25 or >60 yrs).  
- **Gender / Education / Family:** Social patterns visible — may influence repayment behavior.  
- **Missing Data:** Top features with high missing % may require imputation or exclusion.  
- **Boxplots:** Outliers evident in income and credit; can guide risk-focused analysis.  
""")
