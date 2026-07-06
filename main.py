import os

import pandas as pd
import requests
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

try:
    import xgboost as xgb
except ImportError:
    xgb = None


DATA_PATH = "cleaned.csv"
FEATURES = [
    "Term",
    "NoEmp",
    "NewExist",
    "CreateJob",
    "RetainedJob",
    "UrbanRural",
    "RevLineCr",
    "LowDoc",
    "DisbursementGross",
    "GrAppv",
    "SBA_Appv",
    "is_Franchise",
    "NAICS_Sector",
    "RealEstate",
    "Recession",
    "portion",
]

MODEL_CONFIGS = {
    "Logistic Regression": {
        "description": "Fast with good accuracy & interpretable baseline model for structured loan data.",
        "estimator": lambda: LogisticRegression(max_iter=1000, class_weight="balanced"),
    },
    "Random Forest": {
        "description": "Tree ensemble that handles non-linear patterns between loan fields.",
        "estimator": lambda: RandomForestClassifier(
            n_estimators=120,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced_subsample",
        ),
    },
    "XGBoost": {
        "description": "Gradient-boosted trees tuned for strong tabular-data performance.",
        "estimator": lambda: xgb.XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
        if xgb is not None
        else None,
    },
}


st.set_page_config(
    page_title="SBA Loan Approval Predictor",
    layout="wide",
)


def load_local_env(path=".env"):
    if not os.path.exists(path):
        return

    with open(path, "r", encoding="utf-8") as env_file:
        for line in env_file:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


load_local_env()


def get_secret(name, default=None):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return os.getenv(name, default)


@st.cache_data(show_spinner="Loading SBA loan data...")
def load_data():
    df = pd.read_csv(DATA_PATH, usecols=FEATURES + ["MIS_Status"])
    df = df.dropna(subset=FEATURES + ["MIS_Status"])
    return df


@st.cache_resource(show_spinner="Training selected model on the full cleaned dataset...")
def train_selected_model(model_name):
    df = load_data()
    x_data = df[FEATURES]
    y_data = df["MIS_Status"].astype(int)

    stratify = y_data if y_data.nunique() > 1 else None
    x_train, x_test, y_train, y_test = train_test_split(
        x_data,
        y_data,
        test_size=0.2,
        random_state=42,
        stratify=stratify,
    )

    estimator = MODEL_CONFIGS[model_name]["estimator"]()
    if estimator is None:
        return {
            "model": None,
            "accuracy": None,
            "error": "Install xgboost to enable this model.",
            "training_rows": len(df),
        }

    try:
        estimator.fit(x_train, y_train)
        predictions = estimator.predict(x_test)
        return {
            "model": estimator,
            "accuracy": accuracy_score(y_test, predictions),
            "error": None,
            "training_rows": len(df),
        }
    except Exception as exc:
        return {
            "model": None,
            "accuracy": None,
            "error": str(exc),
            "training_rows": len(df),
        }


def prediction_to_text(prediction):
    label = int(prediction)
    if label == 0:
        return "Approved", "The selected model predicts this business loan should be approved."
    return "Denied", "The selected model predicts this business loan should be denied."


def build_input_frame(values):
    return pd.DataFrame([{feature: values[feature] for feature in FEATURES}])


def model_selection_page():
    st.title("SBA Business Loan Approval Predictor")
    st.write(
        "Choose a machine learning model, then enter the applicant and business loan details "
        "to estimate whether the loan should be approved or denied."
    )
    st.info("Steps: choose a model, enter business details, click Predict, then ask the assistant follow-up questions.")

    cols = st.columns(3)
    for index, (model_name, config) in enumerate(MODEL_CONFIGS.items()):
        known_accuracy = st.session_state.get("model_accuracies", {}).get(model_name)
        with cols[index]:
            st.subheader(model_name)
            st.write(config["description"])

            if known_accuracy is not None:
                st.metric("Validation accuracy", f"{known_accuracy:.2%}")
            else:
                st.metric("Validation accuracy", "Not trained yet")
                st.caption("Training starts only after you select this model.")

            if st.button(f"Use {model_name}", key=f"select_{model_name}", use_container_width=True):
                st.session_state.selected_model = model_name
                st.session_state.page = "predict"
                st.session_state.pop("latest_prediction", None)
                st.session_state.pop("chat_messages", None)
                st.session_state.pop("chat_context_key", None)
                st.rerun()


def collect_loan_inputs():
    st.subheader("Business and Loan Application Details")

    left, middle, right = st.columns(3)
    with left:
        term = st.number_input(
            "Loan term in months",
            min_value=1,
            max_value=360,
            value=56,
            step=1,
            help="Enter the repayment duration of the loan in months. Example: 56 means 4 years and 8 months.",
        )
        no_emp = st.number_input(
            "Current number of employees",
            min_value=0,
            value=7,
            step=1,
            help="Enter how many people currently work in the business.",
        )
        create_job = st.number_input(
            "Jobs expected to be created",
            min_value=0,
            value=0,
            step=1,
            help="Enter the number of new jobs the business expects to create using this loan.",
        )
        retained_job = st.number_input(
            "Jobs expected to be retained",
            min_value=0,
            value=7,
            step=1,
            help="Enter the number of existing jobs the loan is expected to help keep.",
        )
        naics_sector = st.number_input(
            "NAICS sector code",
            min_value=0.0,
            max_value=99.0,
            value=42.0,
            step=1.0,
            help=(
                "NAICS means North American Industry Classification System. "
                "Enter the first two digits of the business industry code. "
                "Examples: \n"
                "23 = Construction, \n "
                "31-33 = Manufacturing,\n "
                "42 = Wholesale Trade,\n "
                "44-45 = Retail Trade,\n"
                " 51 = Information/Technology, "
                "54 = Professional, Scientific, and Technical Services, "
                "72 = Accommodation and Food Services."
            ),
        )

    with middle:
        new_exist = st.selectbox(
            "Business status",
            ["Existing business", "New business"],
            help="Choose whether the applicant business is already operating or newly started. The cleaned dataset uses 0 for existing and 1 for new.",
        )
        urban_rural = st.selectbox(
            "Business location",
            ["Undefined", "Urban", "Rural"],
            index=1,
            help="Choose whether the business is located in an urban or rural area. Use Undefined if unknown.",
        )
        rev_line = st.selectbox(
            "Revolving line of credit?",
            ["No", "Yes"],
            index=1,
            help="Choose Yes if this loan works like a credit line where money can be borrowed, repaid, and borrowed again.",
        )
        low_doc = st.selectbox(
            "LowDoc loan program?",
            ["No", "Yes"],
            help="Choose Yes if the loan application uses the SBA LowDoc simplified documentation program.",
        )
        franchise = st.selectbox(
            "Franchise business?",
            ["No", "Yes"],
            help="Choose Yes if the applicant operates under a franchise brand or franchise agreement.",
        )

    with right:
        disbursement_gross = st.number_input(
            "Gross disbursement amount",
            min_value=0.0,
            value=196000.0,
            step=1000.0,
            help="Enter the total amount of money planned to be disbursed to the borrower.",
        )
        gr_appv = st.number_input(
            "Gross approved loan amount",
            min_value=1.0,
            value=100000.0,
            step=1000.0,
            help="Enter the total loan amount approved by the lender before SBA guarantee calculation.",
        )
        sba_appv = st.number_input(
            "SBA approved guaranteed amount",
            min_value=0.0,
            value=50000.0,
            step=1000.0,
            help="Enter the portion of the approved loan amount guaranteed by the SBA.",
        )
        real_estate = st.selectbox(
            "Real estate backed loan?",
            ["No", "Yes"],
            help="Choose Yes if the loan is connected to real estate, such as property purchase or real estate collateral.",
        )
        recession = st.selectbox(
            "Application during recession period?",
            ["No", "Yes"],
            help=(
                "Choose Yes if the loan end date falls between 2007-12-01 and 2009-06-30, "
                "which is how the Recession field was created in the dataset."
            ),
        )

    portion = min(sba_appv / gr_appv, 1.0) if gr_appv else 0.0
    st.caption(f"SBA guaranteed portion used by the model: {portion:.2%}")

    return {
        "Term": term,
        "NoEmp": no_emp,
        "NewExist": {"Existing business": 0, "New business": 1}[new_exist],
        "CreateJob": create_job,
        "RetainedJob": retained_job,
        "UrbanRural": {"Undefined": 0, "Urban": 1, "Rural": 2}[urban_rural],
        "RevLineCr": 1 if rev_line == "Yes" else 0,
        "LowDoc": 1 if low_doc == "Yes" else 0,
        "DisbursementGross": disbursement_gross,
        "GrAppv": gr_appv,
        "SBA_Appv": sba_appv,
        "is_Franchise": 1 if franchise == "Yes" else 0,
        "NAICS_Sector": naics_sector,
        "RealEstate": 1 if real_estate == "Yes" else 0,
        "Recession": 1 if recession == "Yes" else 0,
        "portion": portion,
    }


def call_groq(messages):
    api_key = get_secret("GROQ_API_KEY")
    model_name = get_secret("GROQ_MODEL", "llama-3.1-8b-instant")

    if not api_key:
        return (
            "Add your Groq key as `GROQ_API_KEY` in Streamlit secrets or as an "
            "environment variable to enable the explanation chatbot."
        )

    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model_name,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 220,
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def build_chat_context(model_name, input_values, decision, summary):
    details = "\n".join(f"- {key}: {value}" for key, value in input_values.items())
    return (
        "You are an SBA business loan decision assistant. Explain the machine learning "
        "prediction in plain English using only the supplied applicant inputs and model output. "
        "Keep every answer crisp, concise, and clear. Use at most 5 short bullet points. "
        "Do not write long paragraphs. "
        "Do not claim this is a final bank decision. Give practical, non-discriminatory reasons "
        "why the prediction may be approved or denied and answer follow-up questions.\n\n"
        f"Selected model: {model_name}\n"
        f"Prediction: {decision}\n"
        f"Prediction summary: {summary}\n"
        f"Applicant inputs:\n{details}"
    )


def explanation_chat(model_name, input_values, decision, summary):
    st.divider()
    st.subheader("Loan Decision Assistant")

    context = build_chat_context(model_name, input_values, decision, summary)
    context_key = f"{model_name}:{decision}:{input_values}"

    if st.session_state.get("chat_context_key") != context_key:
        st.session_state.chat_context_key = context_key
        st.session_state.chat_messages = [
            {"role": "system", "content": context},
            {
                "role": "user",
                "content": (
                    "Explain this prediction briefly. Format: Decision, 2-3 key reasons, "
                    "and one practical next step."
                ),
            },
        ]
        with st.spinner("Generating loan decision explanation..."):
            try:
                answer = call_groq(st.session_state.chat_messages)
            except Exception as exc:
                answer = f"Could not generate an AI explanation right now: {exc}"
        st.session_state.chat_messages.append({"role": "assistant", "content": answer})

    for message in st.session_state.chat_messages:
        if message["role"] != "system":
            with st.chat_message(message["role"]):
                st.write(message["content"])

    prompt = st.chat_input("Ask a follow-up about this loan decision")
    if prompt:
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer = call_groq(st.session_state.chat_messages)
                except Exception as exc:
                    answer = f"Could not generate a response right now: {exc}"
                st.write(answer)
        st.session_state.chat_messages.append({"role": "assistant", "content": answer})


def prediction_page():
    selected_model = st.session_state.get("selected_model", "Random Forest")

    top_left, top_right = st.columns([3, 1])
    with top_left:
        st.title(f"{selected_model} Loan Prediction")
        st.write(
            "The selected model is trained on the full cleaned dataset first. "
            "Then you can enter loan details and run a prediction."
        )
    with top_right:
        if st.button("Change model", use_container_width=True):
            st.session_state.page = "select"
            st.session_state.pop("latest_prediction", None)
            st.session_state.pop("chat_messages", None)
            st.session_state.pop("chat_context_key", None)
            st.rerun()

    model_result = train_selected_model(selected_model)
    if model_result.get("error"):
        st.error(f"{selected_model} could not be trained: {model_result['error']}")
        st.stop()

    st.metric("Validation accuracy", f"{model_result['accuracy']:.2%}")
    st.caption(f"Trained using all {model_result['training_rows']:,} rows from `{DATA_PATH}`.")
    st.session_state.setdefault("model_accuracies", {})[selected_model] = model_result["accuracy"]

    input_values = collect_loan_inputs()

    if st.button("Predict loan decision", type="primary", use_container_width=True):
        input_frame = build_input_frame(input_values)
        prediction = model_result["model"].predict(input_frame)[0]
        decision, summary = prediction_to_text(prediction)

        st.session_state.latest_prediction = {
            "model_name": selected_model,
            "input_values": input_values,
            "decision": decision,
            "summary": summary,
        }

    latest = st.session_state.get("latest_prediction")
    if latest:
        decision = latest["decision"]
        summary = latest["summary"]
        if decision == "Approved":
            st.success(summary)
        else:
            st.error(summary)

        st.write("User inputs sent to the ML model:")
        st.write(pd.DataFrame([latest["input_values"]]))
        st.write("Selected ML model output:")
        st.write(
            {
                "selected_model": latest["model_name"],
                "prediction": decision,
                "model_accuracy": f"{model_result['accuracy']:.2%}",
                "training_rows": model_result["training_rows"],
            }
        )

        explanation_chat(
            latest["model_name"],
            latest["input_values"],
            latest["decision"],
            latest["summary"],
        )


def main():
    if "page" not in st.session_state:
        st.session_state.page = "select"

    if st.session_state.page == "predict" and "selected_model" in st.session_state:
        try:
            prediction_page()
        except FileNotFoundError:
            st.error(f"Could not find `{DATA_PATH}`. Keep it in the same folder as `main.py`.")
            st.stop()
    else:
        model_selection_page()


if __name__ == "__main__":
    main()
