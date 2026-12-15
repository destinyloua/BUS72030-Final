# random forest regressor
import numpy as np
from data_split import get_data
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def run_model():
    X_train, X_test, y_train, y_test, features = get_data()

    # Feature scaling - ensures fair distance calculations for Random Forest
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Random Forest Regression
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)

    # Fit model
    rf_model.fit(X_train, y_train)

    # Evaluate model performance
    pred = rf_model.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)

    print("Random Forest Regression Model Performance:")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²: {r2:.2f}")

    return mae, rmse, r2, y_test, pred

# Testing the model
if __name__ == "__main__":
    run_model()