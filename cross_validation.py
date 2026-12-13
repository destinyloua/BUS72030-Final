import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, cross_validate

def evaluate_model_cv(model, X_train, y_train):

    # Create 5 time-series folds
    tscv = TimeSeriesSplit(n_splits=5)

    # Evaluate the model
    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=tscv,
        scoring={
            'MAE': 'neg_mean_absolute_error',
            'RMSE': 'neg_root_mean_squared_error',
            'R2': 'r2'
        }
    )

    # Store results for each fold
    results = pd.DataFrame({
        'MAE': -scores['test_MAE'],
        'RMSE': -scores['test_RMSE'],
        'R2': scores['test_R2']
    })

    return results
