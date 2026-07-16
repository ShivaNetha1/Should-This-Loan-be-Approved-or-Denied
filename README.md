# SBA Business Loan Approval Predictor

## Live Demo

Live app link: https://should-this-loan-be-approved-or-denied.streamlit.app/

## Project Statement

This project combines **data analytics** and **machine learning** to understand historical SBA loan behavior and predict whether a business loan application should be **approved** or **denied**. The goal is to build an end-to-end solution where the dataset is first explored through analytics, then used for model training, prediction, deployment, and AI-powered explanation.

The final application is built with **Streamlit** and includes three model choices:

- Logistic Regression
- Random Forest
- XGBoost

After selecting a model, the selected model is trained on the full cleaned dataset, tested using a train-test split, and then used to predict the user's loan approval result.

The project also includes an SBA data analytics dashboard that presents visual insights from the loan dataset before the machine learning prediction stage.


## Preview

![Model Selection Page](images/preview-1-model-selection.png)

![Loan Input Form](images/preview-2-loan-form.png)

![Prediction](images/prediction.png)

![AI Explanation](images/preview-3-prediction-chatbot.png)

![SBA Data Analytics Dashboard](images/SBA_Dashboard.jpg)


## Problem Overview

Small business lending decisions depend on many factors such as loan amount, term, business type, number of employees, job creation, SBA guarantee amount, real estate backing, recession timing, and industry sector. This project uses those historical patterns to classify whether a loan is likely to be approved or denied.

The target column is:

```text
MIS_Status
```

The app interprets the model output as:

```text
0 = Approved
1 = Denied
```

## Dataset

The original dataset is stored as:

```text
loans.csv
```

The cleaned dataset used by the app is:

```text
cleaned.csv
```

The Streamlit app uses `cleaned.csv` directly for model training and prediction.

Important deployment note:

- `cleaned.csv` is required for the app.
- `loans.csv` is the raw dataset and is not required for the deployed Streamlit app.
- If using GitHub, very large files may need Git LFS or another hosting strategy.

## Project Workflow

The project was built through the following machine learning workflow:

1. Data collection
2. Data cleaning
3. Missing value handling
4. Feature extraction
5. Feature transformation
6. Exploratory data analysis
7. Model selection
8. Train-test splitting
9. Model fitting
10. Prediction
11. Accuracy checking
12. Streamlit app development
13. Groq LLM chatbot integration
14. Data analytics dashboard creation
15. Local testing
16. Deployment preparation

## Data Collection

The project starts with historical SBA loan data. The raw file contains business loan records with columns related to:

- Loan approval date
- Fiscal year
- Loan term
- Number of employees
- Business status
- Jobs created
- Jobs retained
- Franchise information
- Urban or rural location
- Revolving line of credit
- LowDoc program status
- Disbursement amount
- Gross approved amount
- SBA approved guarantee amount
- Loan status
- Industry information

The raw dataset was explored and cleaned in the notebook:

```text
SBA.ipynb
```

## Data Cleaning

The raw data needed cleaning before model training. The cleaned output was saved as:

```text
cleaned.csv
```

Cleaning steps included:

- Removing columns not needed for prediction
- Handling missing values
- Converting categorical values into numeric format
- Creating new derived columns
- Keeping only model-ready columns
- Ensuring the target column is numeric
- Preparing a clean feature matrix for machine learning

The Streamlit app still includes a small defensive line:

```python
df = df.dropna(subset=FEATURES + ["MIS_Status"])
```

This is only a safety check. If `cleaned.csv` already has no missing values, this line removes zero rows.

## Feature Engineering

The final model uses these input features:

```python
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
```

### Feature Meaning

| Feature | Meaning |
|---|---|
| `Term` | Loan repayment term in months |
| `NoEmp` | Number of employees in the business |
| `NewExist` | Whether the business is existing or new |
| `CreateJob` | Number of jobs expected to be created |
| `RetainedJob` | Number of jobs expected to be retained |
| `UrbanRural` | Business location type |
| `RevLineCr` | Whether the loan is a revolving line of credit |
| `LowDoc` | Whether the loan used the LowDoc program |
| `DisbursementGross` | Total amount disbursed |
| `GrAppv` | Gross approved loan amount |
| `SBA_Appv` | SBA guaranteed amount |
| `is_Franchise` | Whether the business is a franchise |
| `NAICS_Sector` | Industry sector code |
| `RealEstate` | Whether the loan is real-estate backed |
| `Recession` | Whether the loan end date falls in recession period |
| `portion` | SBA guaranteed portion of the loan |

## Important Feature Transformations

### NewExist

The cleaned dataset uses:

```text
0 = Existing business
1 = New business
```

This is kept consistent in the Streamlit app:

```python
"NewExist": {"Existing business": 0, "New business": 1}[new_exist]
```

### Recession

The recession feature was created using this condition:

```python
recc_start = pd.Timestamp("2007-12-01")
recc_end = pd.Timestamp("2009-06-30")
df["Recession"] = df["LoanEndDate"].between(recc_start, recc_end).astype(int)
```

So:

```text
0 = Not during recession period
1 = During recession period
```

### SBA Guarantee Portion

The app calculates:

```python
portion = SBA_Appv / GrAppv
```

This represents how much of the loan amount is guaranteed by the SBA.

## Exploratory Data Analysis

During analysis, the dataset was inspected to understand:

- Column data types
- Missing values
- Target distribution
- Numeric feature ranges
- Loan amount patterns
- Business type distribution
- Industry sector values
- Recession-related loan behavior
- Approved vs denied loan patterns

This helped decide which features should be used for prediction and which columns should be removed.

## Data Analytics Dashboard

Along with the machine learning prediction app, this project also includes a data analytics dashboard to present business insights from the SBA loan dataset.

![SBA Data Analytics Dashboard](images/SBA_Dashboard.jpg)

The dashboard gives a visual summary of important loan patterns and helps explain the business side of the dataset before moving into model building.

The analytics part focuses on:

- Understanding overall loan distribution
- Comparing approved and denied loan behavior
- Reviewing loan amount patterns
- Exploring business and industry-level trends
- Observing employee, job creation, and job retention patterns
- Studying SBA guarantee amounts
- Looking at recession-related loan behavior
- Presenting insights in a clear visual format for business users

This analytics layer is important because the machine learning model should not be treated like a black box. Before training models, the data needs to be understood from a business and statistical perspective. The dashboard helps communicate those patterns to non-technical users, managers, recruiters, and decision-makers.

The dashboard supports the project by showing:

- What kind of loan records are present in the dataset
- Which variables may influence loan outcomes
- How different loan features are distributed
- Why certain features were selected for model training
- How raw data was converted into business insight before prediction

## Model Selection

Three models were selected so users can compare different machine learning approaches:

### Logistic Regression

Used as a fast and interpretable baseline model.

```python
LogisticRegression(max_iter=1000, class_weight="balanced")
```

- `max_iter=1000` gives the model more training iterations.
- `class_weight="balanced"` helps when approved and denied classes are not equally distributed.

### Random Forest

Used because it handles non-linear relationships well.

```python
RandomForestClassifier(
    n_estimators=120,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced_subsample",
)
```

Random Forest is useful for tabular data because it combines many decision trees and can capture complex patterns.

### XGBoost

Used because gradient boosting often performs strongly on structured tabular datasets.

```python
XGBClassifier(
    n_estimators=150,
    max_depth=5,
    learning_rate=0.08,
    subsample=0.9,
    colsample_bytree=0.9,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,
)
```

## Training Logic

Training starts only after the user selects a model on the first page.

This means:

- The landing page does not train all models.
- The app waits for the user to choose Logistic Regression, Random Forest, or XGBoost.
- After model selection, only the selected model is trained.
- The selected model uses the full `cleaned.csv` dataset for the train-test process.

The training function is:

```python
train_selected_model(model_name)
```

## Train-Test Split

The app uses:

```python
train_test_split(
    x_data,
    y_data,
    test_size=0.2,
    random_state=42,
    stratify=stratify,
)
```

This means:

- 80 percent of the data is used for training.
- 20 percent of the data is used for testing.
- `random_state=42` keeps the split reproducible.
- `stratify` keeps the target class distribution similar in train and test sets.

The model is fitted on the training split:

```python
estimator.fit(x_train, y_train)
```

Predictions are made on the test split:

```python
predictions = estimator.predict(x_test)
```

Accuracy is calculated using:

```python
accuracy_score(y_test, predictions)
```

## Prediction Flow

The prediction flow in the app is:

1. User opens the Streamlit app.
2. User selects one model.
3. The selected model trains on the full cleaned dataset using train-test split.
4. The app displays the selected model's validation accuracy.
5. User enters business and loan details.
6. App converts the form inputs into the same feature format used during training.
7. User clicks `Predict loan decision`.
8. The model predicts `Approved` or `Denied`.
9. The app displays:
   - User inputs
   - Selected model
   - Prediction result
   - Model accuracy
   - Training row count
10. The Groq-powered assistant explains the result.

## Streamlit App Features

The app is implemented in:

```text
main.py
```

Main app features:

- Model selection page
- Logistic Regression, Random Forest, and XGBoost options
- Accuracy display after model training
- Full business loan input form
- Question-mark help hints for every input
- NAICS sector code guidance
- Recession period explanation
- Prediction output
- Input summary table
- Groq LLM explanation assistant
- Follow-up chat support

## Default Form Values

The default starting values in the loan form are chosen so the models predict a denied loan before the user changes anything. This gives a clear initial prediction state for testing.

The default values include:

| Input | Default |
|---|---:|
| Term | 56 |
| Employees | 7 |
| Jobs created | 0 |
| Jobs retained | 7 |
| Business status | Existing business |
| Business location | Urban |
| Revolving line of credit | Yes |
| LowDoc | No |
| Franchise | No |
| Gross disbursement | 196000 |
| Gross approved loan amount | 100000 |
| SBA guaranteed amount | 50000 |
| NAICS sector | 42 |
| Real estate | No |
| Recession | No |

## AI Chatbot Integration

The app includes a Groq LLM-powered chatbot at the bottom of the prediction page.

The chatbot receives:

- Selected model name
- User input values
- Model prediction
- Prediction summary

It then responds with a short explanation of why the loan may have been approved or denied.

The chatbot is designed to be:

- Crisp
- Concise
- Clear
- Focused on practical reasons
- Able to answer follow-up questions

The app uses:

```text
GROQ_API_KEY
GROQ_MODEL
```

Local `.env` example:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.1-8b-instant
```

For Streamlit Cloud, add these in the app secrets settings instead of committing the key.

## Project Files

| File | Purpose |
|---|---|
| `main.py` | Main Streamlit application |
| `cleaned.csv` | Cleaned dataset used for training and prediction |
| `loans.csv` | Original/raw dataset |
| `SBA.ipynb` | Notebook used for exploration, cleaning, and analysis |
| `logistic.py` | Logistic Regression experiment script |
| `rand_forest.py` | Random Forest experiment script |
| `xgb.py` | XGBoost experiment script |
| `requirements.txt` | Python dependencies for deployment |
| `.env` | Local environment variables, not committed |
| `.gitignore` | Prevents secrets and cache files from being committed |

## Requirements

The project dependencies are listed in:

```text
requirements.txt
```

Current dependencies:

```text
streamlit
pandas
scikit-learn
xgboost
requests
```

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.1-8b-instant
```

Run the app:

```bash
streamlit run main.py
```

Open:

```text
http://localhost:8501
```

## Deployment

The app is prepared for Streamlit deployment.

Recommended deployment steps:

1. Push the project to GitHub.
2. Make sure `main.py`, `requirements.txt`, and `cleaned.csv` are included.
3. Do not commit `.env`.
4. Open Streamlit Community Cloud.
5. Create a new app from the GitHub repository.
6. Select `main.py` as the app entry point.
7. Add Groq secrets in Streamlit settings:

```toml
GROQ_API_KEY = "your_actual_groq_key"
GROQ_MODEL = "llama-3.1-8b-instant"
```

8. Deploy the app.
9. Paste the deployed app URL in the Live Demo section of this README.

## Important Notes

- The model prediction is based on historical data patterns.
- The app should be used as a decision-support demo, not as a final lending authority.
- The app trains only the selected model after model selection.
- The full cleaned dataset is used for the train-test process.
- Accuracy is calculated on the test split after training.
- The chatbot explanation is generated from the model inputs and prediction output.

## Future Improvements

Possible improvements:

- Add more metrics such as precision, recall, F1-score, and confusion matrix
- Add SHAP or feature importance explanations
- Save trained models as `.pkl` files for faster app startup
- Add charts for dataset analysis
- Add user authentication
- Add loan application history
- Add downloadable prediction reports
- Add better validation for unrealistic input combinations
- Add direct NAICS lookup by business category

## Summary

This project covers the complete machine learning lifecycle:

- Raw data collection
- Data cleaning
- Feature engineering
- Exploratory analysis
- Data analytics dashboard creation
- Model selection
- Model training
- Train-test splitting
- Model fitting
- Accuracy checking
- User prediction
- AI explanation
- Streamlit deployment preparation

The final result is a usable web application where end users can choose a model, enter business loan details, predict loan approval status, and ask follow-up questions about the result.
