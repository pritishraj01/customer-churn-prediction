# ChurnScope — customer churn prediction

An educational Streamlit dashboard using your final 10-feature Random Forest. The package does **not** contain the trained model; use the trusted `churn_model.joblib` you downloaded from Colab. Do not use a model file from an unknown source.

## Setup

1. Extract this ZIP. Place `churn_model.joblib` beside `app.py` and `requirements.txt`.
2. Create a new GitHub repository named `customer-churn-prediction`. Upload `app.py`, `requirements.txt`, `README.md`, `.streamlit/config.toml`, and your notebook's downloaded model (create the `.streamlit` folder if you want the included theme; it is optional).
3. In Streamlit Community Cloud, create an app from the repository, select branch `main` and main file `app.py`.
4. **Before deploying**, open Advanced settings and choose Python **3.13** to match the notebook. The requirements pins match the notebook screenshot, but cloud availability and the complete dependency combination have not been verified here.
5. Deploy. Try the sample profile and confirm its prediction matches the notebook using the same inputs. Check Manage app logs if dependency installation fails.

Locally, use Python 3.13, install requirements with `python -m pip install -r requirements.txt`, and run `python -m streamlit run app.py`.

## Model inputs

The app reads the feature ordering from the saved model bundle. It does not apply a scaler. Account status: 1 active, 2 non-active; complaints: 0 no, 1 yes; age group: ordered code 1–5. Use the same customer-value calculation and usage observation period as the training dataset. Customer value is not a currency amount. The dataset records the initial nine months of attributes and observes churn at month 12. Avoid entering information measured after that observation period. The CSV template is an illustrative example; it does not promise a particular prediction.

## Evaluation limitations

Displayed metrics were reported by the notebook on a test split that was already examined at baseline. They are exploratory, not a new independent evaluation. The churn score is not calibrated. No real-world deployment validation was performed. The app can be used to demonstrate the project, not as the sole basis for decisions about customers. Batch upload should contain only non-identifying attributes and synthetic/demo data when the app is public.

Dataset: Iranian Churn (2020), UCI Machine Learning Repository, CC BY 4.0. https://doi.org/10.24432/C5JW3Z
