import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from data_split import get_data

def run_model():
    # Load training and testing data
    X_train, X_test, y_train, y_test, features = get_data()

    # Multiple Linear Regression
    multiple = LinearRegression().fit(X_train, y_train)

    # Regression coefficients
    coef = pd.Series(multiple.coef_, index=features)

    # Evaluate model performance 
    pred = multiple.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)

    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²: {r2:.2f}")

    return mae, rmse, r2, y_test, pred, coef

