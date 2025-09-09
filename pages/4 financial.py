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

st.set_page_config(page_title="Financial Health & Affordability", layout="wide")
st.title(" Financial Health & Affordability ")

# ===================== Sidebar Filters =====================
df_filtered = add_global_filters(df)

# ===================== KPIs =====================
avg_income = df_filtered["AMT_INCOME_TOTAL"].mean()
median_income = df_filtered["AMT_INCOME_TOTAL"].median()
avg_credit = df_filtered["AMT_CREDIT"].mean()
avg_annuity = df_filtered["AMT_ANNUITY"].mean()
avg_goods_price = df_filtered["AMT_GOODS_PRICE"].mean()
avg_dti = (df_filtered["AMT_ANNUITY"] / df_filtered["AMT_INCOME_TOTAL"]).mean()
avg_lti = (df_filtered["AMT_CREDIT"] / df_filtered["AMT_INCOME_TOTAL"]).mean()
income_gap = df_filtered[df_filtered["TARGET"]==0]["AMT_INCOME_TOTAL"].mean() - df_filtered[df_filtered["TARGET"]==1]["AMT_INCOME_TOTAL"].mean()
credit_gap = df_filtered[df_filtered["TARGET"]==0]["AMT_CREDIT"].mean() - df_filtered[df_filtered["TARGET"]==1]["AMT_CREDIT"].mean()
pct_high_credit = (df_filtered["AMT_CREDIT"] > 1_000_000).mean() * 100

# --- Display KPIs ---
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("💵 Avg Annual Income", f"${avg_income:,.0f}")
col2.metric("💰 Median Annual Income", f"${median_income:,.0f}")
col3.metric("💳 Avg Credit Amount", f"${avg_credit:,.0f}")
col4.metric("💸 Avg Annuity", f"${avg_annuity:,.0f}")
col5.metric("🛒 Avg Goods Price", f"${avg_goods_price:,.0f}")

col6, col7, col8, col9, col10 = st.columns(5)
col6.metric("📊 Avg DTI", f"{avg_dti:.2f}")
col7.metric("📊 Avg LTI", f"{avg_lti:.2f}")
col8.metric("💵 Income Gap (Non-Def − Def)", f"${income_gap:,.0f}")
col9.metric("💳 Credit Gap (Non-Def − Def)", f"${credit_gap:,.0f}")
col10.metric("% High Credit (>1M)", f"{pct_high_credit:.2f}%")

st.divider()
st.subheader("📊 Financial Health Charts")

# 1. Histogram — Income distribution
st.subheader("1️⃣ Income Distribution 💵")
fig, ax = plt.subplots()
sns.histplot(df_filtered["AMT_INCOME_TOTAL"], bins=50, color="#FFB6C1", kde=True, ax=ax)
st.pyplot(fig)

# 2. Histogram — Credit distribution
st.subheader("2️⃣ Credit Distribution 💳")
fig, ax = plt.subplots()
sns.histplot(df_filtered["AMT_CREDIT"], bins=50, color="#FF69B4", kde=True, ax=ax)
st.pyplot(fig)

# 3. Histogram — Annuity distribution
st.subheader("3️⃣ Annuity Distribution 💸")
fig, ax = plt.subplots()
sns.histplot(df_filtered["AMT_ANNUITY"], bins=50, color="#FFC0CB", kde=True, ax=ax)
st.pyplot(fig)

# 4. Scatter — Income vs Credit
st.subheader("4️⃣ Income vs Credit 💵💳")
fig, ax = plt.subplots()
ax.scatter(df_filtered["AMT_INCOME_TOTAL"], df_filtered["AMT_CREDIT"], alpha=0.3, color="#FF69B4")
ax.set_xlabel("Income")
ax.set_ylabel("Credit")
st.pyplot(fig)

# 5. Scatter — Income vs Annuity
st.subheader("5️⃣ Income vs Annuity 💵💸")
fig, ax = plt.subplots()
ax.scatter(df_filtered["AMT_INCOME_TOTAL"], df_filtered["AMT_ANNUITY"], alpha=0.3, color="#FFC0CB")
ax.set_xlabel("Income")
ax.set_ylabel("Annuity")
st.pyplot(fig)

# 6. Boxplot — Credit by Target
st.subheader("6️⃣ Credit by Target 💳")
fig, ax = plt.subplots()
sns.boxplot(x="TARGET", y="AMT_CREDIT", data=df_filtered, palette=["#FF69B4","#FFC0CB"], ax=ax)
st.pyplot(fig)

# 7. Boxplot — Income by Target
st.subheader("7️⃣ Income by Target 💵")
fig, ax = plt.subplots()
sns.boxplot(x="TARGET", y="AMT_INCOME_TOTAL", data=df_filtered, palette=["#FF69B4","#FFC0CB"], ax=ax)
st.pyplot(fig)

# 8. KDE / Density — Joint Income–Credit
st.subheader("8️⃣ Joint Density: Income & Credit 💵💳")
fig, ax = plt.subplots(figsize=(6,5))
sns.kdeplot(x=df_filtered["AMT_INCOME_TOTAL"], y=df_filtered["AMT_CREDIT"], fill=True, cmap="pink", ax=ax)
st.pyplot(fig)

# 9. Bar — Income Brackets vs Default Rate
st.subheader("9️⃣ Income Brackets vs Default Rate 💵")
income_bins = [0, 50000, 100000, 200000, 500000, 1_000_000, df_filtered["AMT_INCOME_TOTAL"].max()]
df_filtered["INCOME_BIN"] = pd.cut(df_filtered["AMT_INCOME_TOTAL"], bins=income_bins)
income_default = df_filtered.groupby("INCOME_BIN")["TARGET"].mean() * 100
fig, ax = plt.subplots(figsize=(6,4))
income_default.plot(kind="bar", color="#FF69B4", ax=ax)
ax.set_ylabel("Default Rate %")
st.pyplot(fig)

# 10. Heatmap — Financial variable correlations
st.subheader("🔟 Financial Variables Correlation 🔥")
df_filtered["DTI"] = df_filtered["AMT_ANNUITY"] / df_filtered["AMT_INCOME_TOTAL"]
df_filtered["LTI"] = df_filtered["AMT_CREDIT"] / df_filtered["AMT_INCOME_TOTAL"]
fin_cols = ["AMT_INCOME_TOTAL","AMT_CREDIT","AMT_ANNUITY","DTI","LTI","TARGET"]
fig, ax = plt.subplots(figsize=(6,5))
sns.heatmap(df_filtered[fin_cols].corr(), annot=True, cmap="pink", ax=ax)
st.pyplot(fig)

st.divider()

# ===================== Narrative =====================
st.subheader("💡 Insights & Affordability Thresholds")
st.markdown(f"""
- **DTI & LTI:** Average DTI = {avg_dti:.2f}, Average LTI = {avg_lti:.2f}; defaults rise for DTI > 0.35 and LTI > 6.  
- **Income & Credit:** Non-defaulters earn more and borrow slightly less relative to income.  
- **High Credit (>1M):** {pct_high_credit:.2f}% of applicants have very high credit, representing potential stress points.  
- **Income Brackets:** Default rate increases sharply in lower income brackets; middle-income borrowers have lowest default risk.  
- **Joint Density:** Scatter and KDE plots show most applicants cluster at moderate income & credit levels.  
""")
