
from pathlib import Path
import hashlib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from src.modeling import (
    FEATURES, SCREENING_FEATURES, load_dataset, train_all_models,
    train_single_model, evaluate_model, predict_patient, MODEL_NAMES
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "diabetes_prediction_dataset.csv"

st.set_page_config(
    page_title="سامانه هوشمند تحلیل دیابت",
    page_icon="🩺",
    layout="wide"
)

st.markdown("""
<style>
html,body,.stApp {
    font-family: Tahoma,Arial;
    background:#f3f6f9;
    color:#203647;
}
.block-container {
    max-width:1200px;
    padding-top:1.5rem;
}
[data-testid="stMarkdownContainer"] {
    direction:rtl;
    text-align:right;
}
h1,h2,h3 {color:#173b57;}
[data-testid="stSidebar"] {background:#173b57;}
[data-testid="stSidebar"] * {color:white;}
.stButton>button {
    background:#087f78;
    color:white;
    border:0;
    border-radius:10px;
    font-weight:bold;
    min-height:42px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def get_data(file_hash):
    return load_dataset(DATA_PATH)


def show_header():
    st.markdown("""
    <div style="
        background:linear-gradient(120deg,#173b57,#087f78);
        padding:26px;
        border-radius:18px;
        text-align:right;
        direction:rtl;">
        <h1 style="color:white;margin:0">
            سامانه هوشمند تحلیل و غربالگری دیابت
        </h1>
        <p style="color:#eaf7f7;margin-top:8px">
            تحلیل داده‌های سلامت با الگوریتم‌های یادگیری ماشین
        </p>
    </div>
    """, unsafe_allow_html=True)


def show_patient_result(prediction, probability):
    if prediction == 1:
        st.error("نتیجه مدل: احتمال دیابت وجود دارد.")
    else:
        st.success("نتیجه مدل: دیابت پیش‌بینی نشد.")

    if probability is not None:
        st.metric(
            "احتمال پیش‌بینی‌شده برای کلاس دیابت",
            f"{probability:.2f}%"
        )

    st.warning(
        "این خروجی صرفاً پژوهشی است و تشخیص پزشکی محسوب نمی‌شود."
    )


show_header()

with st.sidebar:
    st.title("🩺 پنل دیابت")
    page = st.radio(
        "انتخاب بخش",
        [
            "تحلیل اطلاعات بیمار",
            "تحلیل الگوریتم‌ها",
            "درباره پروژه"
        ]
    )


if not DATA_PATH.exists():
    st.error(
        "فایل دیتاست پیدا نشد. آن را با نام "
        "diabetes_prediction_dataset.csv داخل پوشه dataset قرار دهید."
    )
    st.stop()


file_hash = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()

try:
    df = get_data(file_hash)
except Exception as exc:
    st.error(f"خطا در خواندن دیتاست: {exc}")
    st.stop()


# ---------------------------------------------------------
# تحلیل اطلاعات بیمار
# ---------------------------------------------------------

if page == "تحلیل اطلاعات بیمار":

    st.header("تحلیل اطلاعات بیمار")

    mode = st.radio(
        "نوع تحلیل",
        [
            "غربالگری اولیه (بدون آزمایش)",
            "تحلیل کامل (با آزمایش)"
        ]
    )

    features = (
        SCREENING_FEATURES
        if mode.startswith("غربالگری")
        else FEATURES
    )

    algorithm = st.selectbox("الگوریتم", MODEL_NAMES)

    c1, c2 = st.columns(2)

    with c1:
        gender = st.selectbox(
            "جنسیت",
            ["Female", "Male", "Other"],
            format_func=lambda x: {
                "Female": "زن",
                "Male": "مرد",
                "Other": "سایر"
            }[x]
        )

        age = st.number_input(
            "سن", 0.0, 100.0, 35.0, 1.0
        )

        hypertension = st.selectbox(
            "فشار خون بالا",
            [0, 1],
            format_func=lambda x: "بله" if x else "خیر"
        )

        heart = st.selectbox(
            "سابقه بیماری قلبی",
            [0, 1],
            format_func=lambda x: "بله" if x else "خیر"
        )

    with c2:
        smoking = st.selectbox(
            "سابقه مصرف دخانیات",
            [
                "never",
                "No Info",
                "current",
                "former",
                "ever",
                "not current"
            ],
            format_func=lambda x: {
                "never": "هرگز",
                "No Info": "نامشخص",
                "current": "در حال حاضر",
                "former": "در گذشته",
                "ever": "در طول عمر",
                "not current": "در حال حاضر خیر"
            }[x]
        )

        bmi = st.number_input(
            "شاخص توده بدنی (BMI)",
            10.0, 80.0, 25.0, 0.1
        )

    patient = {
        "gender": gender,
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart,
        "smoking_history": smoking,
        "bmi": bmi
    }

    if mode.startswith("تحلیل کامل"):

        a, b = st.columns(2)

        with a:
            patient["HbA1c_level"] = st.number_input(
                "HbA1c",
                3.0, 20.0, 5.5, 0.1
            )

        with b:
            patient["blood_glucose_level"] = st.number_input(
                "قند خون (mg/dL)",
                50, 500, 100, 1
            )

    if st.button("تحلیل اطلاعات بیمار", use_container_width=True):

        with st.spinner("در حال آموزش مدل و تحلیل..."):

            model = train_single_model(
                df,
                algorithm,
                features
            )

            prediction, probability = predict_patient(
                model,
                patient,
                features
            )

        show_patient_result(prediction, probability)


# ---------------------------------------------------------
# تحلیل و مقایسه الگوریتم‌ها
# ---------------------------------------------------------

elif page == "تحلیل الگوریتم‌ها":

    st.header("آموزش و مقایسه الگوریتم‌ها")

    mode = st.radio(
        "مجموعه ویژگی",
        [
            "غربالگری اولیه (بدون آزمایش)",
            "تحلیل کامل (با آزمایش)"
        ]
    )

    features = (
        SCREENING_FEATURES
        if mode.startswith("غربالگری")
        else FEATURES
    )

    if st.button(
        "آموزش و ارزیابی همه الگوریتم‌ها",
        use_container_width=True
    ):

        with st.spinner("مدل‌ها در حال آموزش هستند..."):

            results, models, X_test, y_test = train_all_models(
                df,
                features
            )

            st.session_state["eval_pack"] = (
                mode,
                results,
                models,
                X_test,
                y_test
            )

    pack = st.session_state.get("eval_pack")

    if pack and pack[0] == mode:

        _, results, models, X_test, y_test = pack

        st.subheader("جدول مقایسه")

        st.dataframe(
            results.style.format(
                "{:.2f}",
                subset=[
                    c for c in results.columns
                    if c != "الگوریتم"
                ]
            ),
            use_container_width=True,
            hide_index=True
        )

        selected = st.selectbox(
            "مدل برای مشاهده ماتریس درهم‌ریختگی",
            results["الگوریتم"].tolist()
        )

        metrics, pred = evaluate_model(
            models[selected],
            X_test,
            y_test,
            return_predictions=True
        )

        cm = metrics["confusion_matrix"]

        fig, ax = plt.subplots(figsize=(5, 4))

        im = ax.imshow(cm, cmap="GnBu")

        ax.set_xticks(
            [0, 1],
            ["No diabetes", "Diabetes"]
        )

        ax.set_yticks(
            [0, 1],
            ["No diabetes", "Diabetes"]
        )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix - {selected}")

        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, str(cm[i][j]),
                    ha="center",
                    va="center",
                    fontweight="bold"
                )

        fig.colorbar(im, ax=ax)
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("معیارهای مدل انتخاب‌شده")

        st.json({
            k: v
            for k, v in metrics.items()
            if k != "confusion_matrix"
        })

    else:
        st.info(
            "برای مشاهده نتایج، ابتدا دکمه آموزش و ارزیابی را انتخاب کنید."
        )


# ---------------------------------------------------------
# درباره پروژه
# ---------------------------------------------------------

else:

    st.header("درباره پروژه")

    st.markdown("""
    این پروژه با هدف طراحی سامانه پژوهشی پیش‌بینی و غربالگری دیابت
    انجام شده است.

    داده‌ها شامل سن، جنسیت، فشارخون، بیماری قلبی،
    سابقه دخانیات، BMI، HbA1c و قند خون هستند.

    الگوریتم‌های مورد استفاده:

    - رگرسیون لجستیک
    - درخت تصمیم
    - جنگل تصادفی
    - Extra Trees
    - HistGradientBoosting

    معیارهای ارزیابی:

    - Accuracy
    - Error Rate
    - Precision
    - Recall
    - F1
    - Balanced Accuracy
    - ROC-AUC

    **هشدار:** این برنامه ابزار آموزشی و پژوهشی است و
    برای تشخیص یا تصمیم درمانی استفاده نمی‌شود.
    """)
