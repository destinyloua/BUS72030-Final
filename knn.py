# k nearest-neighbour regression 
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from data_split import get_data
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def run_model():
    X_train, X_test, y_train, y_test, features = get_data()

    # Feature scaling - ensures fair distance calculations for KNN
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # KNN Regression
    knn = KNeighborsRegressor()

    # Fit model
    knn.fit(X_train, y_train)

    # Evaluate model performance
    pred = knn.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)

    print("KNN Regression Model Performance:")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²: {r2:.2f}")

    return mae, rmse, r2, y_test, pred


# Testing the model
if __name__ == "__main__":
    run_model()