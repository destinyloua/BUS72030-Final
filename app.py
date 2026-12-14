import streamlit as st
import pandas as pd
from data_split import get_data
import linear_regression as lr
from sklearn.linear_model import LinearRegression
import knn as k
from sklearn.neighbors import KNeighborsRegressor
import random_forest as r 
from sklearn.ensemble import RandomForestRegressor
import cross_validation as cv

# Page configuration
st.set_page_config(
    page_title="Pollution Prediction",
    layout="wide"
)

# Sidebar navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a page:",
    [
        "Home",
        "Multiple Linear Regression",
        "KNN",
        "Random Forest", 
        "Model Comparison"
    ]
)

# Home page
if page == "Home":
    st.title("Air Pollution Prediction")
    st.subheader("Using Weather Conditions to Predict Air Pollution Levels")
    st.write(
        "Destiny Louangsombath & Liam Cabarle"
    )
    st.write(
        "*Can we predict the next air pollution level using " \
        "the current air pollution level and weather conditions?* "
    )

# Multiple Linear Regression page
elif page == "Multiple Linear Regression":
    st.title("Multiple Linear Regression")
    st.write("Explore the results of the Multiple Linear Regression model.")

    mae, rmse, r2, y_test, pred, coef = lr.run_model()
    
    # Display visuals 
    st.subheader("Actual vs. Predicted Pollution")

    chart_data = pd.DataFrame({
        "Actual Pollution": y_test.values[:500],
        "Predicted Pollution": pred[:500]
    })

    st.line_chart(
    chart_data,    
    x_label="Observations",
    y_label="Pollution Level"
    )
    
    st.write(
        "This chart compares the actual pollution levels with the values "
        "predicted by the Multiple Linear Regression model, for the first 500 data points. "
    )

    # Display predicted results table
    st.subheader("Actual vs. Predicted Results (First 100 Rows)")

    results = pd.DataFrame({
        "Actual Pollution": y_test.values,
        "Predicted Pollution": pred
    })

    st.dataframe(
        results.head(100), width="stretch")

    # Display evaluation metrics
    st.subheader("Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", f"{mae:.2f}")
    col2.metric("RMSE", f"{rmse:.2f}")
    col3.metric("R²", f"{r2:.2f}")

    st.caption(
        "**MAE**: Predictions are off by this amount on average. This is low, compared to the range (~994), which " \
        "indicates that the model is performing well."
    )

    st.caption(
        "**RMSE**: This is higher than the MAE, which indicates that there are some large errors in the predictions. " \
    )

    st.caption(
        "**R²**: About 93% of the variance in pollution levels can be explained by the model." 
    )
    
    # Display regression coefficients
    st.subheader("Regression Coefficients")

    coef_data = coef.sort_values().reset_index()
    coef_data.columns = ["Feature", "Coefficient"]

    st.bar_chart(
        coef_data,
        x="Feature",
        y="Coefficient",
        horizontal=True
    )

    st.write(
        "explain this"
    )

# KNN page
elif page == "KNN":
    st.title("K Nearest-Neighbour Regression")
    st.write("Explore the results of the KNN model.")

    mae, rmse, r2, y_test, pred = k.run_model()

    # Display visuals
    st.subheader("Actual vs. Predicted Pollution")

    chart_data = pd.DataFrame({
        "Actual Pollution": y_test.values[:500],
        "Predicted Pollution": pred[:500]
    })

    st.line_chart(
    chart_data,    
    x_label="Observations",
    y_label="Pollution Level"
    )

    st.write(
        "This chart compares the actual pollution levels with the values "
        "predicted by the KNN Regression model, for the first 500 data points."
    )

    # Display predicted results table
    st.subheader("Actual vs. Predicted Results (First 100 Rows)")

    results = pd.DataFrame({
        "Actual Pollution": y_test.values,
        "Predicted Pollution": pred
    })

    st.dataframe(results.head(100), width="stretch")

    # Display evaluation metrics
    st.subheader("Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", f"{mae:.2f}")
    col2.metric("RMSE", f"{rmse:.2f}")
    col3.metric("R²", f"{r2:.2f}")

    st.caption(
        "**MAE**: "
    )

    st.caption(
        "**RMSE**: "
    )

    st.caption(
        "**R²**: "
    )

    st.write(
        "explain this"
    )

    st.subheader("Scaling for KNN")
    st.write(
        "StandardScaler (scikitlearn) was used to scale the predictor variables "
        "before calculating distances. This ensures fair nearest-neighbor comparisons."
    )

# Random Forest page
elif page == "Random Forest":
    st.title("Random Forest Regression")
    st.write("Explore the results of the Random Forest Regression model")

    mae, rmse, r2, y_test, pred = r.run_model()

    # Display visuals
    st.subheader("Actual vs. Predicted Pollution")

    chart_data = pd.DataFrame({
        "Actual Pollution": y_test.values[:500],
        "Predicted Pollution": pred[:500]
    })

    st.line_chart(
        chart_data,    
        x_label="Observations",
        y_label="Pollution Level"
    )

    st.write(
        "This chart compares the actual pollution levels with the values "
        "predicted by the Random Forest model, for the first 500 data points."
    )

    # Display predicted results table
    st.subheader("Actual vs. Predicted Results (First 100 Rows)")

    results = pd.DataFrame({
        "Actual Pollution": y_test.values,
        "Predicted Pollution": pred
    })

    st.dataframe(results.head(100), width="stretch")

    # Display evaluation metrics
    st.subheader("Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", f"{mae:.2f}")
    col2.metric("RMSE", f"{rmse:.2f}")
    col3.metric("R²", f"{r2:.2f}")

    st.caption(
        "**MAE**: "
    )

    st.caption(
        "**RMSE**: "
    )

    st.caption(
        "**R²**: "
    )

    st.write(
        "explain this"
    )
    st.subheader("Scaling for Random Forest Regression")
    st.write(
        "StandardScaler (scikitlearn) was used to scale the predictor variables "
        "before calculating distances. This ensures fair nearest-neighbor comparisons."
    )


# Model comparison page
elif page == "Model Comparison":
    st.title("Model Comparison")
    st.write("Compare the cross-validation performance of different models.")

    # Load training data
    X_train, X_test, y_train, y_test, features = get_data()

    # Cross-validation for Multiple Linear Regression
    lr_cv = cv.evaluate_model_cv(
        LinearRegression(), X_train, y_train
    )

    # Cross-validation for KNN Regression
    knn_cv = cv.evaluate_model_cv(
        KNeighborsRegressor(), X_train, y_train, scale=True
    )

    # Cross-validation for Random Forest Regression 
    rf_cv = cv.evaluate_model_cv(
        RandomForestRegressor(), X_train, y_train, scale=True
    )

    # Calculate average results
    comparison = pd.DataFrame({
        "Model": [
            "Multiple Linear",
            "KNN", 
            "Random Forest"
           
        ],

        "MAE": [
            lr_cv["MAE"].mean(),
            knn_cv["MAE"].mean(), 
            rf_cv["MAE"].mean()
        ],

        "RMSE": [
            lr_cv["RMSE"].mean(),
            knn_cv["RMSE"].mean(), 
            rf_cv["RMSE"].mean()
        ],

        "R²": [
            lr_cv["R2"].mean(),
            knn_cv["R2"].mean(),
            rf_cv["R2"].mean()
        ]
    })

    # Display comparison table
    st.subheader("Cross-Validation Results")
    st.dataframe(comparison.round(3), width="stretch")

    # Display comparison charts
    st.subheader("Model Performance Comparison")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.write("**MAE**")
        st.bar_chart(comparison, x="Model", y="MAE")

    with col2:
        st.write("**RMSE**")
        st.bar_chart(comparison, x="Model", y="RMSE")

    with col3:
        st.write("**R²**")
        st.bar_chart(comparison, x="Model", y="R²")

