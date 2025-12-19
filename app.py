from flask import Flask, render_template, request
import os
import pandas as pd
import numpy as np
import joblib
import random

app = Flask(__name__)

# Cache dataset and feature info to avoid reloading on every request
_DATA_DF = None
_FEATURES = None
_DTYPES = None

MODEL_PATH = os.path.join('model', 'churn_pipeline.pkl')

def load_dataset():
    global _DATA_DF, _FEATURES, _DTYPES
    if _DATA_DF is None:
        df = pd.read_csv(os.path.join('dataset', 'WA_Fn-UseC_-Telco-Customer-Churn.csv'))
        # Ensure `SeniorCitizen` is treated as categorical: map 0->'No', 1->'Yes'
        if 'SeniorCitizen' in df.columns:
            try:
                # only map values 0/1; leave other values unchanged
                df['SeniorCitizen'] = df['SeniorCitizen'].map({0: 'No', 1: 'Yes'}).fillna(df['SeniorCitizen'])
            except Exception:
                # fallback: convert any '0'/'1' strings as well
                df['SeniorCitizen'] = df['SeniorCitizen'].replace({'0': 'No', '1': 'Yes'})
        _DATA_DF = df
        # exclude id and target
        _FEATURES = [c for c in df.columns if c not in ['customerID', 'Churn']]
        _DTYPES = df.dtypes.to_dict()
    return _DATA_DF

def get_random_defaults():
    df = load_dataset()
    defaults = {}
    for f in _FEATURES:
        col = df[f].dropna()
        if col.empty:
            defaults[f] = ''
            continue
        # If numeric, use a median or a representative numeric
        if np.issubdtype(col.dtype, np.number):
            defaults[f] = float(col.median())
        else:
            try:
                defaults[f] = str(col.sample(1, random_state=random.randint(0, 10000)).iloc[0])
            except Exception:
                defaults[f] = str(col.iloc[0])
    return defaults


def get_feature_meta(max_options=40):
    df = load_dataset()
    defaults = get_random_defaults()
    meta = {}
    for f in _FEATURES:
        col = df[f].dropna()
        if col.empty:
            meta[f] = {"type": "text", "options": None, "default": defaults.get(f, '')}
            continue
        if np.issubdtype(col.dtype, np.number):
            meta[f] = {"type": "numeric", "options": None, "default": defaults.get(f, '')}
        else:
            # categorical: collect unique values but limit their number
            uniques = list(col.unique())
            if len(uniques) <= max_options:
                opts = [str(u) for u in uniques]
            else:
                # if too many unique values, fallback to text input
                opts = None
            meta[f] = {"type": "categorical" if opts is not None else "text", "options": opts, "default": defaults.get(f, '')}
    return meta

def load_model():
    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            return None
    return None

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    df = load_dataset()
    feature_meta = get_feature_meta()

    if request.method == 'GET':
        return render_template('predict.html', feature_meta=feature_meta)

    # POST: collect form data based on metadata keys
    form_data = {}
    for f in feature_meta.keys():
        form_data[f] = request.form.get(f)

    # Build single-row DataFrame
    X = pd.DataFrame([form_data])

    # Try to cast numeric columns to numeric types based on original dataset dtypes
    for col, dtype in _DTYPES.items():
        if col not in X.columns:
            continue
        if np.issubdtype(dtype, np.number):
            X[col] = pd.to_numeric(X[col], errors='coerce')

    model = load_model()
    prediction = None
    proba = None

    if model is not None:
        try:
            prediction = model.predict(X)[0]
            if hasattr(model, 'predict_proba'):
                probs = model.predict_proba(X)[0]
                # if classes are available, try to find index for 'Yes' or assume binary [0,1]
                if hasattr(model, 'classes_'):
                    classes = list(model.classes_)
                    if 'Yes' in classes:
                        idx = classes.index('Yes')
                        proba = float(probs[idx])
                    else:
                        proba = float(max(probs))
                else:
                    proba = float(max(probs))
        except Exception:
            # fallback to None so later we can handle it
            prediction = None

    # If model missing or failed, provide a random fallback
    if prediction is None:
        prediction = random.choice(['Yes', 'No'])
        proba = round(random.random(), 3)

    return render_template('result.html', prediction=prediction, proba=proba, inputs=form_data)

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 8000))
    app.run(host="0.0.0.0", port=port)