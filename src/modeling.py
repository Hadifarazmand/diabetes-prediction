
import time
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier
)


FEATURES = [
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "smoking_history",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level"
]

SCREENING_FEATURES = [
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "smoking_history",
    "bmi"
]

TARGET = "diabetes"

MODEL_NAMES = [
    "رگرسیون لجستیک",
    "درخت تصمیم",
    "جنگل تصادفی",
    "درخت‌های بسیار تصادفی",
    "گرادیان تقویتی"
]


def load_dataset(path):

    df = pd.read_csv(path)

    df.columns = df.columns.astype(str).str.strip()

    required = FEATURES + [TARGET]

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"ستون‌های لازم موجود نیستند: {missing}"
        )

    df = df[required].copy()

    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    df = df.dropna(subset=[TARGET])

    df[TARGET] = df[TARGET].astype(int)

    df = df[df[TARGET].isin([0, 1])]

    numeric_columns = [
        "age",
        "hypertension",
        "heart_disease",
        "bmi",
        "HbA1c_level",
        "blood_glucose_level"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    if df.empty or df[TARGET].nunique() != 2:
        raise ValueError(
            "ستون diabetes باید دارای هر دو کلاس صفر و یک باشد."
        )

    return df


def build_pipeline(name, features):

    categorical = [
        c for c in features
        if c in ["gender", "smoking_history"]
    ]

    numeric = [
        c for c in features
        if c not in categorical
    ]

    preprocessor = ColumnTransformer([

        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler())
            ]),
            numeric
        ),

        (
            "cat",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False
                    )
                )
            ]),
            categorical
        )

    ])

    if name == "رگرسیون لجستیک":

        clf = LogisticRegression(
            max_iter=1500,
            class_weight="balanced",
            random_state=42
        )

    elif name == "درخت تصمیم":

        clf = DecisionTreeClassifier(
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42
        )

    elif name == "جنگل تصادفی":

        clf = RandomForestClassifier(
            n_estimators=160,
            max_depth=18,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42
        )

    elif name == "درخت‌های بسیار تصادفی":

        clf = ExtraTreesClassifier(
            n_estimators=160,
            max_depth=18,
            min_samples_leaf=3,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42
        )

    elif name == "گرادیان تقویتی":

        clf = HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.08,
            max_leaf_nodes=20,
            random_state=42
        )

    else:
        raise ValueError("نام الگوریتم معتبر نیست.")

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", clf)
    ])


def split_dataset(df, features):

    return train_test_split(
        df[features],
        df[TARGET],
        test_size=0.20,
        random_state=42,
        stratify=df[TARGET]
    )


def train_single_model(df, name, features):

    X_train, _, y_train, _ = split_dataset(
        df,
        features
    )

    model = build_pipeline(name, features)

    model.fit(X_train, y_train)

    return model


def evaluate_model(
    model,
    X_test,
    y_test,
    return_predictions=False
):

    pred = model.predict(X_test)

    prob = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba")
        else None
    )

    acc = accuracy_score(y_test, pred)

    result = {

        "Accuracy (%)": acc * 100,

        "Error Rate (%)": (1 - acc) * 100,

        "Precision (%)": precision_score(
            y_test,
            pred,
            zero_division=0
        ) * 100,

        "Recall (%)": recall_score(
            y_test,
            pred,
            zero_division=0
        ) * 100,

        "F1 (%)": f1_score(
            y_test,
            pred,
            zero_division=0
        ) * 100,

        "Balanced Accuracy (%)": balanced_accuracy_score(
            y_test,
            pred
        ) * 100,

        "ROC-AUC (%)": (
            roc_auc_score(y_test, prob) * 100
            if prob is not None
            else float("nan")
        ),

        "confusion_matrix": confusion_matrix(
            y_test,
            pred,
            labels=[0, 1]
        ).tolist()

    }

    if return_predictions:
        return result, pred

    return result


def train_all_models(df, features):

    X_train, X_test, y_train, y_test = split_dataset(
        df,
        features
    )

    rows = []
    models = {}

    for name in MODEL_NAMES:

        started = time.time()

        model = build_pipeline(name, features)

        model.fit(X_train, y_train)

        metrics = evaluate_model(
            model,
            X_test,
            y_test
        )

        metrics.pop("confusion_matrix", None)

        rows.append({
            "الگوریتم": name,
            **metrics,
            "زمان آموزش (ثانیه)": time.time() - started
        })

        models[name] = model

    results = pd.DataFrame(rows)

    results = results.sort_values(
        "F1 (%)",
        ascending=False
    ).reset_index(drop=True)

    return results, models, X_test, y_test


def predict_patient(model, patient, features):

    row = pd.DataFrame(
        [{
            f: patient[f]
            for f in features
        }],
        columns=features
    )

    prediction = int(model.predict(row)[0])

    probability = None

    if hasattr(model, "predict_proba"):

        probability = float(
            model.predict_proba(row)[0][1] * 100
        )

    return prediction, probability
