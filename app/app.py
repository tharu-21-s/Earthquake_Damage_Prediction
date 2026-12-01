# ============================================================
# EARTHQUAKE DAMAGE PREDICTION
# Professional Building Assessment Application
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path
from datetime import datetime


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Earthquake Damage Assessment",
    page_icon="🏢",
    layout="wide"
)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data" / "raw"
ASSETS_DIR = PROJECT_ROOT / "assets"


# ============================================================
# 3. SIMPLE PROFESSIONAL DESIGN
# ============================================================

st.markdown("""
<style>

.stApp {
    background-color: #F5F7FA;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

h1, h2, h3 {
    color: #172B4D;
}

[data-testid="stSidebar"] {
    background-color: #172B4D;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 10px;
    border: 1px solid #E2E8F0;
}

.stButton button {
    background-color: #24476B;
    color: white;
    border-radius: 7px;
    border: none;
}

.stButton button:hover {
    background-color: #183653;
    color: white;
}

.stFormSubmitButton button {
    background-color: #24476B;
    color: white;
    width: 100%;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. FIND FILES
# ============================================================

def find_dataset():

    possible_paths = [
        DATA_DIR / "train_values.csv",
        PROJECT_ROOT / "data" / "train_values.csv",
        PROJECT_ROOT / "train_values.csv"
    ]

    for path in possible_paths:

        if path.exists():
            return path

    return None


def find_artifact(keywords, extensions=(".pkl", ".joblib")):

    if not MODEL_DIR.exists():
        return None

    files = list(MODEL_DIR.rglob("*"))

    for file in files:

        if not file.is_file():
            continue

        if file.suffix.lower() not in extensions:
            continue

        name = file.name.lower()

        if all(keyword.lower() in name for keyword in keywords):
            return file

    return None


# ============================================================
# 5. LOAD DATASET
# ============================================================

@st.cache_data
def load_dataset():

    dataset_path = find_dataset()

    if dataset_path is None:

        raise FileNotFoundError(
            "train_values.csv was not found inside data/raw."
        )

    df = pd.read_csv(dataset_path)

    if "building_id" in df.columns:

        df = df.drop(
            columns=["building_id"]
        )

    return df


# ============================================================
# 6. LOAD MODEL
# ============================================================

@st.cache_resource
def load_model_artifacts():

    if not MODEL_DIR.exists():

        raise FileNotFoundError(
            "The models folder does not exist."
        )

    all_files = list(
        MODEL_DIR.rglob("*")
    )

    model_file = None
    preprocessor_file = None
    encoder_file = None
    metadata_file = None

    # --------------------------------------------------------
    # Find model
    # --------------------------------------------------------

    preferred_model_names = [
        "tuned_xgb_model.pkl",
        "xgboost_model.pkl",
        "final_model.pkl",
        "earthquake_damage_model.pkl",
        "best_model.pkl",
        "model.pkl"
    ]

    for preferred in preferred_model_names:

        for file in all_files:

            if (
                file.is_file()
                and file.name.lower() == preferred.lower()
            ):

                model_file = file
                break

        if model_file is not None:
            break

    # --------------------------------------------------------
    # Automatic model search
    # --------------------------------------------------------

    if model_file is None:

        excluded_words = [
            "preprocessor",
            "transformer",
            "encoder",
            "scaler",
            "metadata",
            "metric",
            "feature",
            "importance"
        ]

        candidates = []

        for file in all_files:

            if not file.is_file():
                continue

            if file.suffix.lower() not in [
                ".pkl",
                ".joblib"
            ]:

                continue

            if any(
                word in file.name.lower()
                for word in excluded_words
            ):

                continue

            candidates.append(file)

        if candidates:

            model_file = candidates[0]

    # --------------------------------------------------------
    # Find preprocessor
    # --------------------------------------------------------

    preprocessor_file = find_artifact(
        ["preprocessor"]
    )

    if preprocessor_file is None:

        preprocessor_file = find_artifact(
            ["transformer"]
        )

    # --------------------------------------------------------
    # Find target encoder
    # --------------------------------------------------------

    encoder_file = find_artifact(
        ["target", "encoder"]
    )

    if encoder_file is None:

        encoder_file = find_artifact(
            ["label", "encoder"]
        )

    # --------------------------------------------------------
    # Find metadata
    # --------------------------------------------------------

    for file in all_files:

        if (
            file.is_file()
            and file.suffix.lower() == ".json"
            and (
                "metadata" in file.name.lower()
                or "metric" in file.name.lower()
            )
        ):

            metadata_file = file
            break

    # --------------------------------------------------------
    # Load artifacts
    # --------------------------------------------------------

    if model_file is None:

        raise FileNotFoundError(
            "No trained model file was found inside models folder."
        )

    model = joblib.load(model_file)

    preprocessor = None

    if preprocessor_file:

        preprocessor = joblib.load(
            preprocessor_file
        )

    encoder = None

    if encoder_file:

        encoder = joblib.load(
            encoder_file
        )

    metadata = {}

    if metadata_file:

        try:

            with open(
                metadata_file,
                "r",
                encoding="utf-8"
            ) as f:

                metadata = json.load(f)

        except Exception:

            metadata = {}

    return (
        model,
        preprocessor,
        encoder,
        metadata,
        model_file.name
    )


# ============================================================
# 7. INITIALIZE
# ============================================================

try:

    dataset = load_dataset()

    (
        model,
        preprocessor,
        target_encoder,
        metadata,
        model_name
    ) = load_model_artifacts()

except Exception as error:

    st.error("Application initialization failed.")

    st.exception(error)

    st.stop()


FEATURES = dataset.columns.tolist()


# ============================================================
# 8. SESSION STATE
# ============================================================

if "assessment_history" not in st.session_state:

    st.session_state.assessment_history = []

if "latest_result" not in st.session_state:

    st.session_state.latest_result = None


# ============================================================
# 9. PREDICTION FUNCTION
# ============================================================

def prepare_input(input_df):

    input_df = input_df.copy()

    # Use preprocessor expected columns if available

    if preprocessor is not None:

        expected_columns = getattr(
            preprocessor,
            "feature_names_in_",
            None
        )

        if expected_columns is not None:

            input_df = input_df.reindex(
                columns=list(expected_columns)
            )

        return preprocessor.transform(
            input_df
        )

    return input_df


def predict_damage(input_df):

    prepared_data = prepare_input(
        input_df
    )

    prediction = model.predict(
        prepared_data
    )

    prediction = np.asarray(
        prediction
    ).ravel()[0]

    # Decode prediction if target encoder exists

    if target_encoder is not None:

        try:

            prediction = target_encoder.inverse_transform(
                np.array([int(prediction)])
            )[0]

        except Exception:

            pass

    # Convert encoded grades 0,1,2 to grades 1,2,3
    # only when needed

    try:

        prediction = int(prediction)

    except Exception:

        prediction = int(
            float(prediction)
        )

    if prediction in [0, 1, 2]:

        if target_encoder is None:

            prediction = prediction + 1

    grade = prediction

    confidence = None

    if hasattr(model, "predict_proba"):

        try:

            probabilities = model.predict_proba(
                prepared_data
            )

            confidence = float(
                np.max(probabilities[0])
            )

        except Exception:

            confidence = None

    damage_labels = {
        1: "Low Damage",
        2: "Medium Damage",
        3: "Severe Damage"
    }

    return {
        "grade": grade,
        "damage": damage_labels.get(
            grade,
            "Unknown"
        ),
        "confidence": confidence
    }


# ============================================================
# 10. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="text-align:center;padding:20px 5px">
            <h2>BUILDING ASSESSMENT</h2>
            <p>Earthquake Damage Prediction</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "New Assessment",
            "Assessment History",
            "Model Performance",
            "About Project"
        ]
    )

    st.divider()

    st.caption(
        "MACHINE LEARNING PROJECT"
    )


# ============================================================
# 11. DASHBOARD
# ============================================================

if page == "Dashboard":

    st.title("Earthquake Damage Assessment")

    st.write(
        "A machine learning application for estimating "
        "building damage categories based on building "
        "characteristics and earthquake-related data."
    )

    st.divider()

    banner_candidates = [
        ASSETS_DIR / "earthquake_banner.png",
        ASSETS_DIR / "earthquake_banner.jpg",
        ASSETS_DIR / "earthquake_banner.jpeg"
    ]

    banner = next(
        (
            p for p in banner_candidates
            if p.exists()
        ),
        None
    )

    if banner:

        st.image(
            str(banner),
            use_container_width=True
        )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Dataset Records",
        f"{len(dataset):,}"
    )

    accuracy = metadata.get(
        "accuracy",
        0.7379
    )

    col2.metric(
        "Model Accuracy",
        f"{float(accuracy)*100:.2f}%"
    )

    col3.metric(
        "Damage Classes",
        "3"
    )

    macro_f1 = metadata.get(
        "macro_f1_score",
        0.681
    )

    col4.metric(
        "Macro F1 Score",
        f"{float(macro_f1):.3f}"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Project Overview")

        st.write(
            """
            The project analyzes building characteristics
            to estimate earthquake damage.

            The application allows users to enter building
            information and obtain a predicted damage grade.
            """
        )

    with right:

        st.subheader("Assessment Workflow")

        st.write(
            """
            **1.** Enter building characteristics

            **2.** Prepare input features

            **3.** Apply the trained ML model

            **4.** Display predicted damage category
            """
        )

    st.divider()

    st.subheader("Damage Classification")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.info(
            "**Grade 1**\n\nLow Damage"
        )

    with c2:

        st.warning(
            "**Grade 2**\n\nMedium Damage"
        )

    with c3:

        st.error(
            "**Grade 3**\n\nSevere Damage"
        )


# ============================================================
# 12. NEW ASSESSMENT
# ============================================================

elif page == "New Assessment":

    st.title("Building Assessment")

    st.write(
        "Enter the building details below to estimate "
        "the earthquake damage category."
    )

    st.divider()

    user_values = {}

    # --------------------------------------------------------
    # Categorize features
    # --------------------------------------------------------

    geographic_features = [
        f for f in FEATURES
        if f.startswith("geo_level")
    ]

    building_features = [
        f for f in FEATURES
        if (
            f not in geographic_features
            and not f.startswith("has_secondary_use")
        )
    ]

    usage_features = [
        f for f in FEATURES
        if f.startswith("has_secondary_use")
    ]

    # --------------------------------------------------------
    # FORM
    # --------------------------------------------------------

    with st.form("assessment_form"):

        st.subheader("Location Information")

        cols = st.columns(3)

        for i, feature in enumerate(
            geographic_features
        ):

            values = dataset[feature].dropna()

            options = sorted(
                pd.to_numeric(
                    values,
                    errors="coerce"
                ).dropna().unique().tolist()
            )

            if options:

                with cols[i % 3]:

                    user_values[feature] = st.selectbox(
                        feature.replace(
                            "_",
                            " "
                        ).title(),
                        options,
                        key=feature
                    )

        st.divider()

        st.subheader("Building Characteristics")

        cols = st.columns(2)

        for i, feature in enumerate(
            building_features
        ):

            series = dataset[feature]

            with cols[i % 2]:

                # Categorical features

                if (
                    pd.api.types.is_object_dtype(series)
                    or pd.api.types.is_string_dtype(series)
                ):

                    options = sorted(
                        series.dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    if options:

                        user_values[feature] = st.selectbox(
                            feature.replace(
                                "_",
                                " "
                            ).title(),
                            options,
                            key=feature
                        )

                else:

                    numeric = pd.to_numeric(
                        series,
                        errors="coerce"
                    ).dropna()

                    unique_values = sorted(
                        numeric.unique().tolist()
                    )

                    if len(unique_values) <= 10:

                        user_values[feature] = st.selectbox(
                            feature.replace(
                                "_",
                                " "
                            ).title(),
                            unique_values,
                            key=feature
                        )

                    else:

                        median_value = numeric.median()

                        if pd.api.types.is_integer_dtype(
                            series
                        ):

                            user_values[feature] = st.number_input(
                                feature.replace(
                                    "_",
                                    " "
                                ).title(),
                                value=int(median_value),
                                step=1,
                                key=feature
                            )

                        else:

                            user_values[feature] = st.number_input(
                                feature.replace(
                                    "_",
                                    " "
                                ).title(),
                                value=float(median_value),
                                key=feature
                            )

        st.divider()

        st.subheader("Building Usage")

        cols = st.columns(2)

        for i, feature in enumerate(
            usage_features
        ):

            series = dataset[feature]

            with cols[i % 2]:

                options = sorted(
                    series.dropna().unique().tolist()
                )

                user_values[feature] = st.selectbox(
                    feature.replace(
                        "_",
                        " "
                    ).title(),
                    options,
                    key=feature
                )

        submitted = st.form_submit_button(
            "Predict Damage Grade",
            use_container_width=True
        )

    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    if submitted:

        input_df = pd.DataFrame(
            [user_values]
        )

        input_df = input_df.reindex(
            columns=FEATURES
        )

        try:

            result = predict_damage(
                input_df
            )

            result["date"] = datetime.now().strftime(
                "%d-%m-%Y %H:%M"
            )

            result["details"] = user_values.copy()

            st.session_state.latest_result = result

            st.session_state.assessment_history.append(
                {
                    "Date": result["date"],
                    "Damage Grade": result["grade"],
                    "Category": result["damage"],
                    "Confidence": (
                        result["confidence"]
                    )
                }
            )

            st.success(
                "Prediction completed successfully."
            )

        except Exception as error:

            st.error(
                "Unable to make prediction."
            )

            st.exception(error)

    # --------------------------------------------------------
    # SHOW RESULT
    # --------------------------------------------------------

    if st.session_state.latest_result:

        result = st.session_state.latest_result

        st.divider()

        st.subheader("Prediction Result")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Damage Grade",
            f"Grade {result['grade']}"
        )

        col2.metric(
            "Damage Category",
            result["damage"]
        )

        col3.metric(
            "Prediction Confidence",
            (
                f"{result['confidence']*100:.2f}%"
                if result["confidence"] is not None
                else "Not available"
            )
        )

        if result["grade"] == 1:

            st.success(
                "The model predicts a Low Damage category."
            )

        elif result["grade"] == 2:

            st.warning(
                "The model predicts a Medium Damage category."
            )

        elif result["grade"] == 3:

            st.error(
                "The model predicts a Severe Damage category."
            )

        with st.expander(
            "View entered building details"
        ):

            st.dataframe(
                pd.DataFrame(
                    [result["details"]]
                ),
                use_container_width=True
            )

        st.info(
            "This prediction is for academic and analytical "
            "purposes. It does not replace a professional "
            "structural inspection."
        )


# ============================================================
# 13. ASSESSMENT HISTORY
# ============================================================

elif page == "Assessment History":

    st.title("Assessment History")

    if not st.session_state.assessment_history:

        st.info(
            "No assessments have been completed yet."
        )

    else:

        history_df = pd.DataFrame(
            st.session_state.assessment_history
        )

        st.metric(
            "Total Assessments",
            len(history_df)
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Assessment History",
            history_df.to_csv(
                index=False
            ),
            file_name="assessment_history.csv",
            mime="text/csv"
        )

        if st.button(
            "Clear History"
        ):

            st.session_state.assessment_history = []

            st.rerun()


# ============================================================
# 14. MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.title("Model Performance")

    st.write(
        "Evaluation metrics from the trained machine "
        "learning model."
    )

    st.divider()

    metrics = [
        ("Accuracy", "accuracy"),
        ("Macro F1 Score", "macro_f1_score"),
        ("Balanced Accuracy", "balanced_accuracy"),
        ("Macro Precision", "macro_precision"),
        ("Macro Recall", "macro_recall"),
        ("Weighted F1 Score", "weighted_f1_score")
    ]

    cols = st.columns(3)

    for i, (label, key) in enumerate(metrics):

        value = metadata.get(key)

        if value is None:

            value = {
                "accuracy": 0.7379,
                "macro_f1_score": 0.681
            }.get(key)

        if value is not None:

            if key == "accuracy":

                display = f"{float(value)*100:.2f}%"

            else:

                display = f"{float(value):.3f}"

        else:

            display = "Not available"

        cols[i % 3].metric(
            label,
            display
        )

    st.divider()

    st.subheader("Model Information")

    st.write(
        f"**Model file:** `{model_name}`"
    )

    st.write(
        f"**Training dataset size:** {len(dataset):,} buildings"
    )

    st.write(
        f"**Input features:** {len(FEATURES)}"
    )

    st.write(
        "**Output classes:** Grade 1, Grade 2 and Grade 3"
    )

    if "grade_3_precision" in metadata:

        st.metric(
            "Grade 3 Precision",
            f"{metadata['grade_3_precision']:.3f}"
        )

    if "grade_3_recall" in metadata:

        st.metric(
            "Grade 3 Recall",
            f"{metadata['grade_3_recall']:.3f}"
        )


# ============================================================
# 15. ABOUT PROJECT
# ============================================================

elif page == "About Project":

    st.title("About the Project")

    st.divider()

    st.subheader("Objective")

    st.write(
        """
        The objective of this project is to estimate
        earthquake damage to buildings using machine
        learning techniques.
        """
    )

    st.subheader("Problem Statement")

    st.write(
        """
        Earthquake damage can depend on geographical location,
        construction materials, building age, structure,
        building height and usage.

        This project uses historical building data to
        classify buildings into damage categories.
        """
    )

    st.subheader("Dataset")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Records",
        f"{len(dataset):,}"
    )

    c2.metric(
        "Features",
        len(FEATURES)
    )

    c3.metric(
        "Classes",
        3
    )

    st.subheader("Project Workflow")

    st.markdown("""
    1. Dataset collection
    2. Data inspection and preprocessing
    3. Exploratory data analysis
    4. Feature engineering
    5. Model training
    6. Model evaluation
    7. Model deployment
    8. User input and prediction
    """)

    st.subheader("Technologies Used")

    st.write("""
    Python · Pandas · NumPy · Scikit-learn · XGBoost ·
    Joblib · Streamlit
    """)

    st.warning(
        "This application is a machine learning academic "
        "project. It must not be used as the only basis "
        "for real building safety decisions."
    )


# ============================================================
# 16. FOOTER
# ============================================================

st.divider()

st.caption(
    "Earthquake Damage Prediction | Building Assessment | "
    "Machine Learning Academic Project"
)