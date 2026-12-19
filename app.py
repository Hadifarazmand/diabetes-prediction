import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier
)

warnings.filterwarnings("ignore")


# ==================================================
# 1. تنظیمات صفحه
# ==================================================

st.set_page_config(
    page_title="سامانه پیش‌بینی دیابت",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. طراحی رابط کاربری و اصلاح رنگ‌ها
# ==================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Vazirmatn', sans-serif !important;
}

.stApp {
    background-color: #F3F6FA;
    color: #24364B;
}

/* تیترها */

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp h5 {
    color: #17365D !important;
    font-family: 'Vazirmatn', sans-serif !important;
    font-weight: 800 !important;
}

/* متن‌های معمولی */

.stApp [data-testid="stMarkdownContainer"] p {
    color: #26394F;
}

.stApp label {
    color: #24364B !important;
    font-weight: 600 !important;
}

/* منوی کناری */

section[data-testid="stSidebar"] {
    background-color: #142D4E !important;
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
    font-family: 'Vazirmatn', sans-serif !important;
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #FFFFFF !important;
}

/* سربرگ */

.hero {
    background: linear-gradient(120deg, #142D4E, #176B87);
    padding: 27px;
    border-radius: 16px;
    margin-bottom: 25px;
}

.hero-title {
    color: #FFFFFF !important;
    font-size: 27px;
    font-weight: 800;
}

.hero-description {
    color: #EAF4FA !important;
    margin-top: 12px;
    font-size: 14px;
}

/* کارت‌های آماری */

div[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    border: 1px solid #DCE5EF;
    padding: 18px;
    border-radius: 14px;
    box-shadow: 0 3px 12px rgba(20,45,78,0.05);
}

div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] p {
    color: #43566D !important;
}

div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] div {
    color: #17365D !important;
    font-weight: 800 !important;
}

/* ورودی‌های متنی و عددی */

.stApp input,
.stApp textarea {
    background-color: #FFFFFF !important;
    color: #17365D !important;
    -webkit-text-fill-color: #17365D !important;
    border: 1px solid #B8C9D9 !important;
    border-radius: 9px !important;
    font-family: 'Vazirmatn', sans-serif !important;
}

/* فهرست‌های انتخابی */

.stApp [data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #17365D !important;
    border-color: #B8C9D9 !important;
}

.stApp [data-baseweb="select"] span,
.stApp [data-baseweb="select"] div,
.stApp [data-baseweb="select"] input {
    color: #17365D !important;
    -webkit-text-fill-color: #17365D !important;
}

.stApp [data-baseweb="select"] svg {
    fill: #17365D !important;
    color: #17365D !important;
}

/* منوی بازشونده */

div[data-baseweb="popover"],
div[data-baseweb="menu"],
ul[data-testid="stSelectboxVirtualDropdown"] {
    background-color: #FFFFFF !important;
}

div[data-baseweb="popover"] *,
div[data-baseweb="menu"] *,
ul[data-testid="stSelectboxVirtualDropdown"] * {
    color: #17365D !important;
    -webkit-text-fill-color: #17365D !important;
    font-family: 'Vazirmatn', sans-serif !important;
}

li[role="option"] {
    background-color: #FFFFFF !important;
    color: #17365D !important;
}

li[role="option"]:hover {
    background-color: #E5F1FA !important;
}

li[aria-selected="true"] {
    background-color: #DCECF7 !important;
    color: #17365D !important;
}

/* فرم بیمار */

div[data-testid="stForm"] {
    background-color: #FFFFFF !important;
    border: 1px solid #DCE5EF;
    border-radius: 15px;
    padding: 20px;
}

/* دکمه‌ها */

.stButton > button,
.stFormSubmitButton > button {
    background-color: #176B87 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: 700;
    font-family: 'Vazirmatn', sans-serif !important;
}

.stButton > button p,
.stFormSubmitButton > button p {
    color: #FFFFFF !important;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #10536B !important;
    color: #FFFFFF !important;
}

/* پیام‌های عمومی راهنما */

div[data-testid="stAlert"] {
    background-color: #E5F1FA !important;
    border: 1px solid #B8D6E9 !important;
    border-radius: 10px !important;
}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span,
div[data-testid="stAlert"] div {
    color: #17365D !important;
}

/* پیام اختصاصی انتظار برای مشاهده آمار */

.info-white {
    background-color: #176B87 !important;
    border: 1px solid #176B87;
    border-radius: 10px;
    padding: 15px;
    color: #FFFFFF !important;
    font-weight: 600;
    line-height: 2;
}

.info-white * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* نتیجه اختصاصی مدل */

.result-white {
    background-color: #176B87 !important;
    border: 1px solid #176B87;
    border-radius: 12px;
    padding: 18px;
    margin: 12px 0;
    color: #FFFFFF !important;
    font-size: 18px;
    font-weight: 800;
    line-height: 2;
}

.result-white * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* کادر راهنما */

.notice {
    background-color: #E5F1FA !important;
    border-right: 5px solid #176B87;
    border-radius: 10px;
    padding: 16px;
    color: #17365D !important;
    line-height: 2;
    margin: 12px 0;
}

.notice b {
    color: #102C4C !important;
}

/* کادر موفقیت */

.success-box {
    background-color: #E5F5EC !important;
    border-right: 5px solid #198754;
    border-radius: 10px;
    padding: 17px;
    color: #14532D !important;
    line-height: 2;
}

.success-box b {
    color: #14532D !important;
}

/* کادر هشدار */

.warning-box {
    background-color: #FFF3DF !important;
    border-right: 5px solid #E59B27;
    border-radius: 10px;
    padding: 17px;
    color: #754C00 !important;
    line-height: 2;
}

.warning-box b {
    color: #754C00 !important;
}

/* جدول */

div[data-testid="stDataFrame"] {
    background-color: #FFFFFF !important;
    border-radius: 12px;
}

/* بخش‌های بازشونده */

details {
    background-color: #FFFFFF;
    border: 1px solid #DCE5EF;
    border-radius: 10px;
    padding: 8px;
}

details summary {
    color: #17365D !important;
    font-weight: 700;
}

/* جداکننده */

hr {
    border-color: #DCE5EF;
}

/* راهنمای کوچک */

.stCaption,
[data-testid="stCaptionContainer"] {
    color: #52657D !important;
}

</style>
""", unsafe_allow_html=True)
