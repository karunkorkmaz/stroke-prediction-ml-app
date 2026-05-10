# ============================================================
# 🧠 Stroke Prediction ML App
# ============================================================
#
# Educational proof-of-concept Streamlit app.
#
# Developed by:
# Karun Korkmaz, MD
# Cardiac Surgeon & Clinical Cardiac Physiologist
#
# This app allows the user to:
# ✅ Enter patient-level clinical/demographic data
# ✅ Choose one of four trained ML models
# ✅ Generate a stroke prediction
# ✅ Show predicted stroke probability
# ✅ Show model metrics
# ✅ Compare all trained models
# ✅ Visualize model comparison charts
# ✅ Interpret metrics in beginner-friendly language
# ✅ Measure prediction time
#
# Models included:
# 1. Logistic Regression
# 2. KNN Classifier
# 3. Random Forest Classifier
# 4. XGBoost Classifier
#
# ⚠️ Important:
# This is NOT a medical device.
# It is only an educational proof-of-concept.
# ============================================================


# ============================================================
# 📚 Import required libraries
# ============================================================

# 🧠 streamlit creates the web app interface
import streamlit as st

# 🐼 pandas helps us create patient input tables and load metrics
import pandas as pd

# ⏱️ time helps us measure prediction speed
import time

# 💾 joblib loads saved machine learning pipelines
import joblib

# 📁 pathlib helps us safely work with file paths
from pathlib import Path

# 📊 plotly creates interactive charts for the Streamlit app
import plotly.express as px


# ============================================================
# ⚙️ Page configuration
# ============================================================

st.set_page_config(
    page_title="Stroke Prediction ML App",
    page_icon="🧠",
    layout="wide"
)


# ============================================================
# 📁 Define project paths
# ============================================================

# 📌 BASE_DIR is the folder where app.py is located
BASE_DIR = Path(__file__).resolve().parent

# 📌 Folder containing saved models and metrics
MODELS_DIR = BASE_DIR / "models"


# ============================================================
# 🎨 App title and introduction
# ============================================================

st.title("🧠 Stroke Prediction Machine Learning App")
st.caption("Educational proof-of-concept for learning healthcare machine learning")

st.markdown(
    """
    **Developed by:**  
    **Karun Korkmaz, MD**  
    *Cardiac Surgeon & Clinical Cardiac Physiologist*
    """
)

st.markdown(
    """
    This app demonstrates how different machine learning models can be used for
    **binary classification** in a healthcare dataset.

    The task is to predict whether a patient belongs to the:

    - `0 = No stroke`
    - `1 = Stroke`

    You can choose between four trained models:

    1. Logistic Regression  
    2. KNN Classifier  
    3. Random Forest Classifier  
    4. XGBoost Classifier  

    ⚠️ **Important disclaimer:**  
    This application is an educational proof-of-concept only.  
    It is **not a medical device** and must **not** be used for real clinical decision-making.
    """
)


# ============================================================
# 🧠 Model file dictionary
# ============================================================

MODEL_FILES = {
    "Logistic Regression": "logistic_regression_model.pkl",
    "KNN Classifier": "knn_model.pkl",
    "Random Forest Classifier": "random_forest_model.pkl",
    "XGBoost Classifier": "xgboost_model.pkl"
}


# ============================================================
# 📊 Metrics file dictionary
# ============================================================

METRIC_FILES = {
    "Logistic Regression": "logistic_regression_metrics.csv",
    "KNN Classifier": "knn_metrics.csv",
    "Random Forest Classifier": "random_forest_metrics.csv",
    "XGBoost Classifier": "xgboost_metrics.csv"
}


# ============================================================
# 📊 Combined model comparison file
# ============================================================

MODEL_COMPARISON_FILE = "model_comparison.csv"


# ============================================================
# 🧠 Model explanation dictionary
# ============================================================

MODEL_EXPLANATIONS = {
    "Logistic Regression": """
    **Logistic Regression** is a classic baseline model for binary classification.

    It estimates the probability of the positive class, which is stroke in this project.

    In this project, Logistic Regression used `class_weight="balanced"` to give more
    importance to the rare stroke class.

    Educationally, this model is useful because it is simple, fast, interpretable,
    and provides a strong baseline.
    """,

    "KNN Classifier": """
    **K-Nearest Neighbors** is a similarity-based model.

    It predicts a patient's class by looking at the most similar patients in the training data.

    KNN is useful educationally because it teaches the idea of distance-based classification.

    However, in this project, KNN achieved high accuracy but failed to detect stroke cases.
    This shows why accuracy alone can be misleading in imbalanced healthcare datasets.
    """,

    "Random Forest Classifier": """
    **Random Forest** is an ensemble model made of many decision trees.

    It can capture non-linear patterns and interactions between clinical variables.

    In this project, Random Forest used `class_weight="balanced"` to help the model
    pay more attention to stroke cases.

    Its behavior was similar to Logistic Regression: good recall but many false positives.
    """,

    "XGBoost Classifier": """
    **XGBoost** is a gradient boosting model.

    It builds trees sequentially, where each new tree tries to correct previous errors.

    In this project, XGBoost used `scale_pos_weight` to handle class imbalance.

    In our experiment, XGBoost showed the best overall balance among the sensitive models:
    it preserved high recall while reducing false positives compared with Logistic Regression
    and Random Forest.
    """
}


# ============================================================
# 📊 Metric explanation dictionary
# ============================================================

METRIC_EXPLANATIONS = {
    "Accuracy": """
    **Accuracy** tells us the percentage of all patients correctly classified.

    However, in this dataset, accuracy can be misleading because most patients did not have stroke.

    A model can achieve high accuracy by predicting “No Stroke” for almost everyone.
    This is exactly what happened with KNN in our experiment.
    """,

    "Precision": """
    **Precision** answers this question:

    Among patients predicted as stroke-risk, how many truly had stroke?

    Low precision means many false positives.

    In this project, precision was low for the sensitive models because they generated many false alarms.
    """,

    "Recall": """
    **Recall**, also called sensitivity, answers this question:

    Among patients who truly had stroke, how many did the model detect?

    In healthcare screening tasks, recall is often very important because missing true positive cases
    may be clinically serious.

    In this project, Logistic Regression, Random Forest, and XGBoost reached 80% recall.
    """,

    "F1-score": """
    **F1-score** combines precision and recall into one metric.

    It is useful when we want a balance between detecting stroke cases and avoiding too many false alarms.

    In our experiment, XGBoost had the best F1-score.
    """,

    "ROC-AUC": """
    **ROC-AUC** measures how well the model separates stroke from no-stroke patients
    across many possible decision thresholds.

    A value closer to 1.0 is better.

    ROC-AUC is useful, but in highly imbalanced datasets we should also look at PR-AUC.
    """,

    "PR-AUC": """
    **PR-AUC** means Precision-Recall Area Under the Curve.

    It is especially useful for imbalanced datasets where the positive class is rare.

    Because stroke cases are rare in this dataset, PR-AUC is very important.
    """
}


# ============================================================
# 📊 Chart explanation dictionary
# ============================================================

CHART_EXPLANATIONS = {
    "Accuracy": """
    Accuracy can look impressive in imbalanced datasets, but it may hide poor detection of the minority class.

    In this project, KNN had the highest accuracy but detected zero stroke cases.
    """,

    "Precision": """
    Precision tells us how many predicted stroke cases were truly stroke cases.

    Higher precision means fewer false alarms.
    """,

    "Recall": """
    Recall tells us how many true stroke cases were detected.

    For educational screening tasks, recall is very important.
    """,

    "F1-score": """
    F1-score balances precision and recall.

    It is useful when we want one summary metric for imbalanced classification.
    """,

    "ROC-AUC": """
    ROC-AUC measures general discrimination ability across thresholds.

    It tells us how well the model ranks stroke versus no-stroke patients.
    """,

    "PR-AUC": """
    PR-AUC is especially useful when the positive class is rare.

    Since stroke cases are uncommon in this dataset, PR-AUC is clinically and educationally informative.
    """,

    "Prediction Time per Patient (seconds)": """
    Prediction time shows how quickly each model can generate a prediction for one patient.

    KNN is usually slower because it compares new patients with many stored training examples.
    """
}


# ============================================================
# 💾 Load model function
# ============================================================

@st.cache_resource
def load_model(model_name):
    """
    Load a saved machine learning pipeline.

    The saved pipeline already contains:
    ✅ preprocessing steps
    ✅ trained ML model

    This means the app can safely accept raw user input.
    """

    model_path = MODELS_DIR / MODEL_FILES[model_name]

    model = joblib.load(model_path)

    return model


# ============================================================
# 📊 Load selected model metrics function
# ============================================================

@st.cache_data
def load_metrics(model_name):
    """
    Load the saved metric table for the selected model.
    """

    metric_path = MODELS_DIR / METRIC_FILES[model_name]

    metrics_df = pd.read_csv(metric_path)

    return metrics_df


# ============================================================
# 📊 Load all-model comparison function
# ============================================================

@st.cache_data
def load_model_comparison():
    """
    Load the saved comparison table for all trained models.

    This table allows the app to compare:
    ✅ Logistic Regression
    ✅ KNN
    ✅ Random Forest
    ✅ XGBoost
    """

    comparison_path = MODELS_DIR / MODEL_COMPARISON_FILE

    comparison_df = pd.read_csv(comparison_path)

    return comparison_df


# ============================================================
# 🧮 Risk interpretation helper
# ============================================================

def interpret_probability(probability):
    """
    Convert predicted stroke probability into an educational risk label.

    Important:
    These cut-offs are arbitrary educational labels.
    They are NOT clinically validated decision thresholds.
    """

    if probability < 0.20:
        return (
            "🟢 Low model-estimated probability",
            "The model estimated a relatively low probability of stroke."
        )

    elif probability < 0.50:
        return (
            "🟡 Intermediate model-estimated probability",
            "The model estimated an intermediate probability of stroke."
        )

    else:
        return (
            "🔴 High model-estimated probability",
            "The model estimated a high probability of stroke."
        )


# ============================================================
# 📊 Bar chart helper function
# ============================================================

def create_metric_bar_chart(data, metric_name):
    """
    Create an interactive Plotly bar chart for a selected metric.

    Parameters
    ----------
    data : pandas DataFrame
        The all-model comparison table.

    metric_name : str
        The metric column to visualize.
    """

    fig = px.bar(
        data,
        x="Model",
        y=metric_name,
        text=metric_name,
        title=f"Model Comparison — {metric_name}"
    )

    # ✨ Make the chart easier to read
    fig.update_traces(
        texttemplate="%{text:.4f}",
        textposition="outside"
    )

    fig.update_layout(
        xaxis_title="Model",
        yaxis_title=metric_name,
        uniformtext_minsize=8,
        uniformtext_mode="hide"
    )

    return fig


# ============================================================
# 🧾 Sidebar — Model selection
# ============================================================

st.sidebar.header("🤖 Model Selection")

selected_model_name = st.sidebar.selectbox(
    "Choose a trained model:",
    list(MODEL_FILES.keys())
)

st.sidebar.markdown("---")

st.sidebar.markdown("### 🧠 Selected model")
st.sidebar.info(selected_model_name)

st.sidebar.markdown("---")

st.sidebar.markdown(
    """
    ### 👨‍⚕️ Developer

    **Karun Korkmaz, MD**  
    *Cardiac Surgeon & Clinical Cardiac Physiologist*
    """
)

st.sidebar.markdown("---")

st.sidebar.warning(
    """
    Educational proof-of-concept only.  
    Not for clinical decision-making.
    """
)


# ============================================================
# 🧾 Main layout
# ============================================================

left_col, right_col = st.columns([1, 1])


# ============================================================
# 🧍 Patient input section
# ============================================================

with left_col:

    st.subheader("🧍 Patient Input")

    st.markdown(
        """
        Enter patient characteristics below.

        These fields match the original dataset features.
        """
    )

    # --------------------------------------------------------
    # 🔢 Numerical inputs
    # --------------------------------------------------------

    age = st.slider(
        "👵 Age",
        min_value=0.0,
        max_value=100.0,
        value=60.0,
        step=1.0
    )

    avg_glucose_level = st.number_input(
        "🍬 Average glucose level",
        min_value=40.0,
        max_value=300.0,
        value=105.0,
        step=1.0
    )

    bmi = st.number_input(
        "⚖️ BMI",
        min_value=10.0,
        max_value=80.0,
        value=28.0,
        step=0.1
    )

    # --------------------------------------------------------
    # 🧾 Binary clinical variables
    # --------------------------------------------------------

    hypertension = st.selectbox(
        "🩸 Hypertension",
        options=[0, 1],
        format_func=lambda x: "No hypertension" if x == 0 else "Hypertension"
    )

    heart_disease = st.selectbox(
        "❤️ Heart disease",
        options=[0, 1],
        format_func=lambda x: "No heart disease" if x == 0 else "Heart disease"
    )

    # --------------------------------------------------------
    # 🔤 Categorical inputs
    # --------------------------------------------------------

    gender = st.selectbox(
        "🚻 Gender",
        options=["Female", "Male", "Other"]
    )

    ever_married = st.selectbox(
        "💍 Ever married",
        options=["No", "Yes"]
    )

    work_type = st.selectbox(
        "🧑‍💼 Work type",
        options=[
            "Private",
            "Self-employed",
            "Govt_job",
            "children",
            "Never_worked"
        ]
    )

    residence_type = st.selectbox(
        "🏡 Residence type",
        options=["Urban", "Rural"]
    )

    smoking_status = st.selectbox(
        "🚬 Smoking status",
        options=[
            "never smoked",
            "formerly smoked",
            "smokes",
            "Unknown"
        ]
    )


# ============================================================
# 🔮 Prediction and result section
# ============================================================

with right_col:

    st.subheader("🔮 Prediction Result")

    # 🧾 Create a single-row DataFrame from user input
    #
    # Important:
    # The column names must match the original training data exactly.
    patient_data = pd.DataFrame(
        {
            "gender": [gender],
            "age": [age],
            "hypertension": [hypertension],
            "heart_disease": [heart_disease],
            "ever_married": [ever_married],
            "work_type": [work_type],
            "Residence_type": [residence_type],
            "avg_glucose_level": [avg_glucose_level],
            "bmi": [bmi],
            "smoking_status": [smoking_status]
        }
    )

    st.markdown("### 🧾 Input patient data")
    st.dataframe(patient_data, use_container_width=True)

    predict_button = st.button("🧠 Predict Stroke Risk")

    if predict_button:

        # 💾 Load selected model
        model = load_model(selected_model_name)

        # ⏱️ Measure prediction time
        start_time = time.time()

        # 🔮 Predict class
        prediction = model.predict(patient_data)[0]

        # 📈 Predict stroke probability
        probability = model.predict_proba(patient_data)[0][1]

        end_time = time.time()

        prediction_time = end_time - start_time

        # 🧠 Interpret probability
        risk_label, risk_text = interpret_probability(probability)

        st.markdown("---")

        if prediction == 1:
            st.error("🔴 Model prediction: Stroke")
        else:
            st.success("🟢 Model prediction: No Stroke")

        st.metric(
            label="Predicted stroke probability",
            value=f"{probability * 100:.2f}%"
        )

        st.metric(
            label="Prediction time",
            value=f"{prediction_time:.6f} seconds"
        )

        st.markdown(f"### {risk_label}")
        st.write(risk_text)

        st.warning(
            """
            ⚠️ This result is generated by an educational ML model.
            It must not be used for real clinical decision-making.
            """
        )


# ============================================================
# 📊 Selected model metrics section
# ============================================================

st.markdown("---")
st.header("📊 Selected Model Performance")

metrics_df = load_metrics(selected_model_name)

# 🔢 Round metric table for nicer display
metrics_display = metrics_df.copy()

numeric_columns = metrics_display.select_dtypes(include="number").columns
metrics_display[numeric_columns] = metrics_display[numeric_columns].round(4)

st.dataframe(metrics_display, use_container_width=True)


# ============================================================
# 📊 All-model comparison section
# ============================================================

st.markdown("---")
st.header("📊 All Models Comparison")

st.markdown(
    """
    This table compares all four trained models side by side.

    The most important educational lesson is that **accuracy alone can be misleading**.

    In this experiment, KNN had the highest accuracy but detected **zero stroke cases**.
    """
)

comparison_df = load_model_comparison()

comparison_display = comparison_df.copy()

numeric_columns = comparison_display.select_dtypes(include="number").columns
comparison_display[numeric_columns] = comparison_display[numeric_columns].round(4)

st.dataframe(comparison_display, use_container_width=True)

st.info(
    """
    🧠 **Educational interpretation:**  

    - KNN has high accuracy but failed to detect stroke cases.  
    - Logistic Regression, Random Forest, and XGBoost all reached 80% recall.  
    - XGBoost had the best F1-score and the best precision among the sensitive models.  
    - Therefore, XGBoost currently appears to be the best balanced model in this proof-of-concept.
    """
)


# ============================================================
# 📈 Interactive model-comparison charts
# ============================================================

st.markdown("---")
st.header("📈 Visual Model Comparison Dashboard")

st.markdown(
    """
    The charts below make the model comparison easier to understand visually.

    Use the metric selector to explore how the models behave differently.
    """
)

chart_metric = st.selectbox(
    "📊 Choose a metric to visualize:",
    [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "PR-AUC",
        "Prediction Time per Patient (seconds)"
    ],
    key="chart_metric_selector"
)

chart_col_1, chart_col_2 = st.columns([2, 1])

with chart_col_1:

    fig = create_metric_bar_chart(
        data=comparison_display,
        metric_name=chart_metric
    )

    # ✅ Unique key prevents StreamlitDuplicateElementId error
    st.plotly_chart(
        fig,
        use_container_width=True,
        key="selected_metric_plotly_chart"
    )

with chart_col_2:

    st.subheader("🧠 Chart interpretation")
    st.markdown(CHART_EXPLANATIONS[chart_metric])

    if chart_metric == "Accuracy":
        st.warning(
            """
            ⚠️ Accuracy is not enough here.

            KNN looks excellent by accuracy, but it detected no stroke cases.
            """
        )

    elif chart_metric == "Recall":
        st.success(
            """
            ✅ Recall highlights the models that detected true stroke cases.

            Logistic Regression, Random Forest, and XGBoost all reached 80% recall.
            """
        )

    elif chart_metric == "F1-score":
        st.info(
            """
            🧠 XGBoost had the best F1-score in this experiment.
            """
        )


# ============================================================
# 📊 Quick multi-chart dashboard
# ============================================================

st.markdown("---")
st.header("📊 Quick Multi-Metric Overview")

st.markdown(
    """
    This section shows several important metrics together.

    It is useful for teaching why one metric alone is not enough.
    """
)

overview_col_1, overview_col_2 = st.columns(2)

with overview_col_1:

    recall_fig = create_metric_bar_chart(
        data=comparison_display,
        metric_name="Recall"
    )

    # ✅ Unique key prevents duplicate chart ID error
    st.plotly_chart(
        recall_fig,
        use_container_width=True,
        key="recall_overview_plotly_chart"
    )

    f1_fig = create_metric_bar_chart(
        data=comparison_display,
        metric_name="F1-score"
    )

    # ✅ Unique key prevents duplicate chart ID error
    st.plotly_chart(
        f1_fig,
        use_container_width=True,
        key="f1_overview_plotly_chart"
    )

with overview_col_2:

    precision_fig = create_metric_bar_chart(
        data=comparison_display,
        metric_name="Precision"
    )

    # ✅ Unique key prevents duplicate chart ID error
    st.plotly_chart(
        precision_fig,
        use_container_width=True,
        key="precision_overview_plotly_chart"
    )

    pr_auc_fig = create_metric_bar_chart(
        data=comparison_display,
        metric_name="PR-AUC"
    )

    # ✅ Unique key prevents duplicate chart ID error
    st.plotly_chart(
        pr_auc_fig,
        use_container_width=True,
        key="pr_auc_overview_plotly_chart"
    )


# ============================================================
# 🧠 Metric interpretation section
# ============================================================

st.markdown("---")
st.subheader("🧠 How to interpret these metrics")

metric_tabs = st.tabs(
    [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "PR-AUC"
    ]
)

for tab, metric_name in zip(metric_tabs, METRIC_EXPLANATIONS.keys()):
    with tab:
        st.markdown(METRIC_EXPLANATIONS[metric_name])


# ============================================================
# 🤖 Model explanation section
# ============================================================

st.markdown("---")
st.header("🤖 Selected Model Explanation")

st.markdown(MODEL_EXPLANATIONS[selected_model_name])


# ============================================================
# 🧠 Educational conclusion
# ============================================================

st.markdown("---")
st.header("🧠 Educational Take-Home Message")

st.markdown(
    """
    This project demonstrates several important lessons in healthcare machine learning:

    - **Accuracy can be misleading** when the dataset is imbalanced.
    - **Recall** is important when we want to detect rare but clinically important outcomes.
    - **Precision** tells us how many predicted positive cases are truly positive.
    - **KNN showed high accuracy but missed all stroke cases** in our experiment.
    - **XGBoost showed the best overall balance** among the sensitive models.
    - Model outputs should always be interpreted with clinical caution.

    ⚠️ This application is for education only.
    """
)


# ============================================================
# 👨‍⚕️ Professional footer
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div style='text-align: center; color: gray; font-size: 0.9em; line-height: 1.6;'>
        Developed by <strong>Karun Korkmaz, MD</strong><br>
        Cardiac Surgeon & Clinical Cardiac Physiologist<br>
        Educational proof-of-concept for healthcare machine learning
    </div>
    """,
    unsafe_allow_html=True
)