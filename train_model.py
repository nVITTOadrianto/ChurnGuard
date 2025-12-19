import os
import joblib
import warnings
import argparse

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

def load_data(path):
    df = pd.read_csv(path)
    return df


def build_and_train(df, model_out_path, random_state=42):
    # Basic cleaning to match notebook
    df = df.copy()
    # Convert SeniorCitizen from 0/1 to 'No'/'Yes' (not strictly necessary but follows notebook)
    if 'SeniorCitizen' in df.columns:
        df['SeniorCitizen'] = df['SeniorCitizen'].map({0: 'No', 1: 'Yes'})

    # Convert TotalCharges to numeric
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

    # Drop rows with NaN after conversion
    df = df.dropna()

    # Define features
    target_col = 'Churn'
    id_col = 'customerID'
    if target_col not in df.columns:
        raise RuntimeError(f"Target column '{target_col}' not found in dataset")

    X = df.drop([id_col, target_col], axis=1, errors='ignore')
    y = df[target_col]

    # If target is 'Yes'/'No' strings, convert to 1/0
    if y.dtype == object or y.dtype.name == 'category':
        y = y.map({'Yes': 1, 'No': 0}).astype(int)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    # Determine numeric vs categorical
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    # Build transformers
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols),
        ],
        remainder='drop',
        sparse_threshold=0
    )

    # Fit preprocessor on training set
    X_train_trans = preprocessor.fit_transform(X_train)
    X_test_trans = preprocessor.transform(X_test)

    # Train classifier
    clf = RandomForestClassifier(n_estimators=100, random_state=random_state, class_weight='balanced')
    clf.fit(X_train_trans, y_train)

    # Evaluate
    y_pred = clf.predict(X_test_trans)
    y_prob = None
    try:
        y_prob = clf.predict_proba(X_test_trans)[:, 1]
    except Exception:
        pass

    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))
    if y_prob is not None:
        try:
            auc = roc_auc_score(y_test, y_prob)
            print("ROC-AUC:", auc)
        except Exception:
            pass

    # Create a pipeline that includes preprocessor and trained model
    pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', clf)])

    # Ensure model directory
    os.makedirs(os.path.dirname(model_out_path), exist_ok=True)
    joblib.dump(pipeline, model_out_path)
    print(f"Saved pipeline to: {model_out_path}")


def main():
    parser = argparse.ArgumentParser(description='Train churn model and export pipeline')
    parser.add_argument('--data', default=os.path.join('dataset', 'WA_Fn-UseC_-Telco-Customer-Churn.csv'), help='Path to dataset CSV')
    parser.add_argument('--out', default=os.path.join('model', 'churn_pipeline.pkl'), help='Output pipeline path')
    args = parser.parse_args()

    warnings.filterwarnings('ignore')

    print('Loading data from:', args.data)
    df = load_data(args.data)
    build_and_train(df, args.out)


if __name__ == '__main__':
    main()
