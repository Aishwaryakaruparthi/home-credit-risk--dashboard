import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from utils.load_data import load_data
from utils.preprocess import preprocess_data
from utils.apply_filters import add_global_filters

# ===================== Baby Pink Mode =====================
theme = st.sidebar.selectbox("Select Theme", ["Baby Pink", "Dark"])
if theme == "Baby Pink":
    st.markdown(
        """
        <style>
        .main { background-color: #FFF0F5; color: #4A0A3B; }
        </style>
        """, unsafe_allow_html=True
    )
elif theme == "Dark":
    st.markdown(
        """
        <style>
        .main { background-color: #0E1117; color: #FFFFFF; }
        </style>
        """, unsafe_allow_html=True
    )

# ===================== Load Data =====================
df = preprocess_data(load_data(r"C:\myproject1\application_train.csv"))

st.set_page_config(page_title="Applicant Profile Dashboard", layout="wide")
st.title(" Applicant Profile — Household & Human Factors")

# ===================== Sidebar Filters =====================
df_filtered = add_global_filters(df)
df_filtered["TARGET"] = df_filtered["TARGET"].astype(str)
df_filtered["TARGET_NUM"] = df_filtered["TARGET"].astype(int)  # numeric for calculations

# ===================== KPIs =====================
male_pct = (df_filtered[df_filtered["CODE_GENDER"] == "M"].shape[0] / len(df_filtered)) * 100
female_pct = (df_filtered[df_filtered["CODE_GENDER"] == "F"].shape[0] / len(df_filtered)) * 100
avg_age_def = df_filtered.loc[df_filtered["TARGET_NUM"] == 1, "AGE_YEARS"].mean()
avg_age_nondef = df_filtered.loc[df_filtered["TARGET_NUM"] == 0, "AGE_YEARS"].mean()
with_children_pct = (df_filtered[df_filtered["CNT_CHILDREN"] > 0].shape[0] / len(df_filtered)) * 100
avg_family_size = df_filtered["CNT_FAM_MEMBERS"].mean()
married_pct = (df_filtered[df_filtered["NAME_FAMILY_STATUS"].str.contains("Married")].shape[0] / len(df_filtered)) * 100
higher_edu = (df_filtered[df_filtered["NAME_EDUCATION_TYPE"].isin(
    ["Higher education", "Academic degree", "Incomplete higher"])].shape[0] / len(df_filtered)) * 100
with_parents_pct = (df_filtered[df_filtered["NAME_HOUSING_TYPE"] == "With parents"].shape[0] / len(df_filtered)) * 100
working_pct = (df_filtered["OCCUPATION_TYPE"].notna().shape[0] / len(df_filtered)) * 100
avg_emp_years = df_filtered["EMPLOYMENT_YEARS"].mean()

# Display KPIs in 2 rows
kpi_cols1 = st.columns(5)
kpi_cols1[0].metric("% Male", f"{male_pct:.1f}%")
kpi_cols1[1].metric("% Female", f"{female_pct:.1f}%")
kpi_cols1[2].metric("Avg Age (Def.)", f"{avg_age_def:.1f}")
kpi_cols1[3].metric("Avg Age (Non-Def.)", f"{avg_age_nondef:.1f}")
kpi_cols1[4].metric("% With Children", f"{with_children_pct:.1f}%")

kpi_cols2 = st.columns(5)
kpi_cols2[0].metric("Avg Family Size", f"{avg_family_size:.2f}")
kpi_cols2[1].metric("% Married", f"{married_pct:.1f}%")
kpi_cols2[2].metric("% Higher Edu.", f"{higher_edu:.1f}%")
kpi_cols2[3].metric("% With Parents", f"{with_parents_pct:.1f}%")
kpi_cols2[4].metric("% Working", f"{working_pct:.1f}%")

st.metric("Avg Employment Years", f"{avg_emp_years:.1f}")
st.divider()

# ===================== Graphs (Baby Pink Layout) =====================
st.subheader(" Human Factors & Household Structure")

pink_primary = "#FFB6C1"
pink_secondary = "#FFC0CB"
high_risk_color = "#FF69B4"

# Row 1: Age Distribution + Age vs Target
c1, c2 = st.columns(2)
with c1:
    fig = px.histogram(df_filtered, x="AGE_YEARS", nbins=40, title="Age Distribution",
                       color_discrete_sequence=[pink_primary])
    fig.update_layout(bargap=0.1, template="plotly_white" if theme=="Baby Pink" else "plotly_dark")
    st.plotly_chart(fig, use_container_width=True)
with c2:
    fig = px.box(df_filtered, x="TARGET_NUM", y="AGE_YEARS", color="TARGET_NUM",
                 color_discrete_map={0:pink_primary, 1:pink_secondary},
                 title="Age vs Target (Box Plot)")
    fig.update_layout(template="plotly_white" if theme=="Baby Pink" else "plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

# Row 2: Gender + Family Status
c1, c2 = st.columns(2)
with c1:
    fig = px.histogram(df_filtered, x="CODE_GENDER", title="Gender Distribution",
                       color_discrete_sequence=[pink_primary])
    fig.update_layout(template="plotly_white" if theme=="Baby Pink" else "plotly_dark")
    st.plotly_chart(fig, use_container_width=True)
with c2:
    fig = px.histogram(df_filtered, y="NAME_FAMILY_STATUS", title="Family Status Distribution",
                       color_discrete_sequence=[pink_secondary])
    fig.update_layout(template="plotly_white" if theme=="Baby Pink" else "plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

# Row 3: Education + Occupation Risk
c1, c2 = st.columns(2)
with c1:
    edu_risk = df_filtered.groupby("NAME_EDUCATION_TYPE")["TARGET_NUM"].mean().reset_index()
    edu_risk["color"] = np.where(edu_risk["TARGET_NUM"] > 0.3, high_risk_color, pink_secondary)
    fig = px.bar(edu_risk, x="NAME_EDUCATION_TYPE", y="TARGET_NUM",
                 color="color", color_discrete_map="identity",
                 title="Avg Default Rate by Education (High Risk Highlighted)")
    fig.update_layout(yaxis_title="Avg Default Rate",
                      template="plotly_white" if theme=="Baby Pink" else "plotly_dark")
    st.plotly_chart(fig, use_container_width=True)
with c2:
    occ_risk = df_filtered.groupby("OCCUPATION_TYPE")["TARGET_NUM"].mean().reset_index()
    occ_risk = occ_risk.sort_values("TARGET_NUM", ascending=False).head(10)
    occ_risk["color"] = np.where(occ_risk["TARGET_NUM"] > 0.3, high_risk_color, pink_secondary)
    fig = px.bar(occ_risk, x="TARGET_NUM", y="OCCUPATION_TYPE", orientation="h",
                 color="color", color_discrete_map="identity",
                 title="Top 10 Occupations by Default Risk (High Risk Highlighted)")
    fig.update_layout(xaxis_title="Avg Default Rate",
                      template="plotly_white" if theme=="Baby Pink" else "plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

# Row 4: Housing + Children + Correlation
c1, c2, c3 = st.columns([1,1,1])
with c1:
    housing_risk = df_filtered.groupby("NAME_HOUSING_TYPE")["TARGET_NUM"].mean().reset_index()
    colors = [high_risk_color if x > 0.3 else pink_secondary for x in housing_risk["TARGET_NUM"]]
    fig = px.pie(housing_risk, names="NAME_HOUSING_TYPE", values="TARGET_NUM",
                 color_discrete_sequence=colors,
                 title="Avg Default Risk by Housing Type")
    fig.update_layout(template="plotly_white" if theme=="Baby Pink" else "plotly_dark")
    st.plotly_chart(fig, use_container_width=True)
with c2:
    fig = px.histogram(df_filtered, x="CNT_CHILDREN", color="TARGET_NUM",
                       title="Children Count Distribution by Default",
                       color_discrete_map={0:pink_primary, 1:pink_secondary})
    fig.update_layout(template="plotly_white" if theme=="Baby Pink" else "plotly_dark")
    st.plotly_chart(fig, use_container_width=True)
with c3:
    corr = df_filtered[["AGE_YEARS","CNT_CHILDREN","CNT_FAM_MEMBERS","TARGET_NUM"]].astype(float).corr()
    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns,
        y=corr.columns,
        colorscale='Pinkyl',
        zmin=-1, zmax=1,
        text=corr.values,
        hovertemplate="Variable1: %{y}<br>Variable2: %{x}<br>Correlation: %{z:.2f}<extra></extra>"
    ))
    fig.update_layout(title="Correlation: Age, Children, Family Size, Target",
                      template="plotly_white" if theme=="Baby Pink" else "plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ===================== Narrative =====================
st.subheader(" Insights & Red Flags")

def highlight_risk(value):
    return f"<span style='color:{high_risk_color}; font-weight:bold'>{value:.1f}%</span>" if value > 0.3 else f"{value:.1f}%"

edu_highlight = ", ".join([f"{row['NAME_EDUCATION_TYPE']} ({highlight_risk(row['TARGET_NUM'])})"
                           for _, row in edu_risk.iterrows()])
occ_highlight = ", ".join([f"{row['OCCUPATION_TYPE']} ({highlight_risk(row['TARGET_NUM'])})"
                           for _, row in occ_risk.iterrows()])
housing_highlight = ", ".join([f"{row['NAME_HOUSING_TYPE']} ({highlight_risk(row['TARGET_NUM'])})"
                               for _, row in housing_risk.iterrows()])

st.markdown(f"""
 Life-stage patterns: Younger (<30) & older (>60) applicants show higher default risk.  
 Family structure: {with_children_pct:.1f}% have children; larger families slightly higher risk.  
 Education high-risk: {edu_highlight}  
 Occupation high-risk: {occ_highlight}  
 Housing type high-risk: {housing_highlight}  
""", unsafe_allow_html=True)

# ===================== Download =====================
st.download_button(
    " Download Filtered Data (CSV)",
    df_filtered.to_csv(index=False).encode("utf-8"),
    "filtered_applicants.csv",
    "text/csv",
)
