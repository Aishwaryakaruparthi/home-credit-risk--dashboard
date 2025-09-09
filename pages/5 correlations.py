import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from utils.load_data import load_data
from utils.preprocess import preprocess_data
from utils.apply_filters import add_global_filters

# ===================== Page Config =====================
st.set_page_config(page_title="Page 5 — Correlations & Drivers", layout="wide")
st.title("Page 5 — Correlations, Drivers & Interactive Slice-and-Dice")

# ===================== Theme =====================
pink_light = "#FFE4E1"
pink_mid = "#FFB6C1"
pink_dark = "#FF1493"

st.markdown("<style>.main { background-color: #FFF0F5; color: #4A0A3B; }</style>", unsafe_allow_html=True)

# ===================== Load & Preprocess =====================
df = preprocess_data(load_data(r"C:\myproject1\application_train.csv"))
df["TARGET_NUM"] = df["TARGET"].astype(int)
df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365.25
df["EMPLOYMENT_YEARS"] = (-df["DAYS_EMPLOYED"] / 365.25).clip(0)
df["DTI"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
df["LTI"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
df["ANNUITY_TO_CREDIT"] = df["AMT_ANNUITY"] / df["AMT_CREDIT"]

numeric_cols = ["AMT_INCOME_TOTAL","AMT_CREDIT","AGE_YEARS","EMPLOYMENT_YEARS",
                "CNT_FAM_MEMBERS","DTI","LTI","ANNUITY_TO_CREDIT"]

# ===================== Sidebar Filters =====================
st.sidebar.subheader("Global Filters")
df_filtered = add_global_filters(df)

# ===================== Session State for Drilldown =====================
if "selected_filter" not in st.session_state:
    st.session_state.selected_filter = {}

def apply_drilldown(df):
    df_copy = df.copy()
    for key, val in st.session_state.selected_filter.items():
        df_copy = df_copy[df_copy[key] == val]
    return df_copy

df_active = apply_drilldown(df_filtered)

# ===================== Pink Gradient =====================
def pink_gradient(val, min_val, max_val):
    ratio = (val - min_val) / (max_val - min_val + 1e-9)
    if ratio < 0.33:
        return pink_light
    elif ratio < 0.66:
        return pink_mid
    else:
        return pink_dark

# ===================== KPIs =====================
st.subheader("KPIs")
corr_matrix = df_active[numeric_cols + ["TARGET_NUM"]].corr()
top5_pos = corr_matrix["TARGET_NUM"].sort_values(ascending=False)[1:6]
top5_neg = corr_matrix["TARGET_NUM"].sort_values()[:5]
var_explained_top5 = sum(top5_pos.abs())
features_gt_0_5 = (corr_matrix["TARGET_NUM"].abs() > 0.5).sum() - 1

kpi_cols = st.columns(5)
kpi_cols[0].metric("Top 5 +Corr vs TARGET", ", ".join(top5_pos.index))
kpi_cols[1].metric("Top 5 −Corr vs TARGET", ", ".join(top5_neg.index))
kpi_cols[2].metric("Variance Explained Top5", f"{var_explained_top5:.2f}")
kpi_cols[3].metric("# Features |corr|>0.5", f"{features_gt_0_5}")
kpi_cols[4].metric("Filtered Rows", f"{len(df_active)}")

st.divider()

# ===================== 10 Graphs =====================
st.subheader("Graphs —")

# 1. Correlation Heatmap
fig_corr = go.Figure(data=go.Heatmap(
    z=corr_matrix.values,
    x=corr_matrix.columns,
    y=corr_matrix.columns,
    colorscale=[[0, pink_light],[0.5, pink_mid],[1, pink_dark]],
    zmin=-1, zmax=1,
    hovertemplate="Variable1: %{y}<br>Variable2: %{x}<br>Correlation: %{z:.2f}<extra></extra>"
))
fig_corr.update_layout(title="Correlation Heatmap", template="plotly_white")
st.plotly_chart(fig_corr, use_container_width=True)

# 2. |Correlation| Bar vs TARGET
corr_target = corr_matrix["TARGET_NUM"].drop("TARGET_NUM").abs().sort_values(ascending=False)
fig_bar_corr = px.bar(x=corr_target.index, y=corr_target.values,
                      color=[pink_gradient(v, corr_target.min(), corr_target.max()) for v in corr_target.values],
                      color_discrete_map="identity", title="|Correlation| vs TARGET")
fig_bar_corr.update_layout(yaxis_title="|Correlation|", showlegend=False, template="plotly_white")
st.plotly_chart(fig_bar_corr, use_container_width=True)

# 3. Scatter: Age vs Credit
df_active["color_target"] = df_active["TARGET_NUM"].apply(lambda x: pink_gradient(x, 0, 1))
fig_scatter1 = px.scatter(df_active, x="AGE_YEARS", y="AMT_CREDIT", color="color_target", title="Age vs Credit")
fig_scatter1.update_traces(marker=dict(size=7))
fig_scatter1.update_layout(showlegend=False, template="plotly_white")
st.plotly_chart(fig_scatter1, use_container_width=True)

# 4. Scatter: Age vs Income
fig_scatter2 = px.scatter(df_active, x="AGE_YEARS", y="AMT_INCOME_TOTAL", color="color_target", title="Age vs Income")
fig_scatter2.update_traces(marker=dict(size=7))
fig_scatter2.update_layout(showlegend=False, template="plotly_white")
st.plotly_chart(fig_scatter2, use_container_width=True)

# 5. Scatter: Employment Years vs TARGET
fig_scatter3 = px.scatter(df_active, x="EMPLOYMENT_YEARS", y="TARGET_NUM", color="color_target", title="Employment Years vs TARGET")
fig_scatter3.update_traces(marker=dict(size=7))
fig_scatter3.update_layout(showlegend=False, template="plotly_white")
st.plotly_chart(fig_scatter3, use_container_width=True)

# 6. Boxplot: Credit by Education
fig_box1 = px.box(df_active, x="NAME_EDUCATION_TYPE", y="AMT_CREDIT", color_discrete_sequence=[pink_mid], title="Credit by Education")
st.plotly_chart(fig_box1, use_container_width=True)

# 7. Boxplot: Income by Family Status
fig_box2 = px.box(df_active, x="NAME_FAMILY_STATUS", y="AMT_INCOME_TOTAL", color_discrete_sequence=[pink_light], title="Income by Family Status")
st.plotly_chart(fig_box2, use_container_width=True)

# 8. Pair Plot: Income, Credit, Annuity, TARGET
pair_cols = ["AMT_INCOME_TOTAL","AMT_CREDIT","AMT_ANNUITY","TARGET_NUM"]
fig_pair = px.scatter_matrix(df_active[pair_cols], color=df_active["TARGET_NUM"].apply(lambda x: pink_gradient(x, 0, 1)), title="Pair Plot: Income, Credit, Annuity, TARGET")
fig_pair.update_layout(showlegend=False, template="plotly_white")
st.plotly_chart(fig_pair, use_container_width=True)

# 9. Filtered Bar: Default Rate by Gender
gender_default = df_active.groupby("CODE_GENDER")["TARGET_NUM"].mean().reset_index()
gender_default["color"] = [pink_gradient(v, 0, 1) for v in gender_default["TARGET_NUM"]]
fig_gender = px.bar(gender_default, x="CODE_GENDER", y="TARGET_NUM", color="color", color_discrete_map="identity", title="Default Rate by Gender")
fig_gender.update_layout(showlegend=False, yaxis_title="Avg Default Rate", template="plotly_white")
st.plotly_chart(fig_gender, use_container_width=True)

# 10. Filtered Bar: Default Rate by Education
edu_default = df_active.groupby("NAME_EDUCATION_TYPE")["TARGET_NUM"].mean().reset_index()
edu_default["color"] = [pink_gradient(v, 0, 1) for v in edu_default["TARGET_NUM"]]
fig_edu = px.bar(edu_default, x="NAME_EDUCATION_TYPE", y="TARGET_NUM", color="color", color_discrete_map="identity", title="Default Rate by Education")
fig_edu.update_layout(showlegend=False, yaxis_title="Avg Default Rate", template="plotly_white")
st.plotly_chart(fig_edu, use_container_width=True)

st.divider()

# ===================== Narrative =====================
st.subheader("Insights & Policy Suggestions")
st.markdown(f"""
- Younger (<30) & older (>60) applicants show higher default risk.
- High LTI and DTI segments are high-risk.
- Education high-risk: {', '.join(edu_default[edu_default['TARGET_NUM']>0.3]['NAME_EDUCATION_TYPE'].tolist())}
- Policy suggestions: Minimum income floor, LTI caps, extra verification for high-risk occupations.
""", unsafe_allow_html=True)

# ===================== Download =====================
st.download_button(
    "Download Filtered Data (CSV)",
    df_active.to_csv(index=False).encode("utf-8"),
    "filtered_page5.csv",
    "text/csv",
)
