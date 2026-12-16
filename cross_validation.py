import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def evaluate_model_cv(model, X_train, y_train, scale=False):
    tscv = TimeSeriesSplit(n_splits=5)

    results = []

    for train_index, val_index in tscv.split(X_train):

        X_fold_train = X_train.iloc[train_index]
        X_fold_val = X_train.iloc[val_index]

        y_fold_train = y_train.iloc[train_index]
        y_fold_val = y_train.iloc[val_index]

        # Feature scaling (KNN and Random Forest)
        if scale:
            scaler = StandardScaler()
            X_fold_train = scaler.fit_transform(X_fold_train)
            X_fold_val = scaler.transform(X_fold_val)

        # Fit model
        fold_model = clone(model)
        fold_model.fit(X_fold_train, y_fold_train)

        # Predictions
        pred = fold_model.predict(X_fold_val)

        # Evaluate model performance
        mae = mean_absolute_error(y_fold_val, pred)
        rmse = np.sqrt(mean_squared_error(y_fold_val, pred))
        r2 = r2_score(y_fold_val, pred)

        results.append({
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

    return pd.DataFrame(results)