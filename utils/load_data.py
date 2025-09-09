import pandas as pd
import streamlit as st
import numpy as np

@st.cache_data
def load_data(file_path="C:\myproject1\application_train.csv"):
    df = pd.read_csv(file_path)
    return df