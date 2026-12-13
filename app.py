import streamlit as st
import pandas as pd
from data_split import get_data
import linear_regression as lr
from sklearn.linear_model import LinearRegression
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
        "Model 2",
        "Model 3", 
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

    st.line_chart(chart_data)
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
        results.head(100),
        use_container_width=True
    )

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

# Model 2 page
elif page == "Model 2":
    st.title("Model 2")
    st.write("Explore the results of Model 2.")

# Model 3 page
elif page == "Model 3":
    st.title("Model 3")
    st.write("Explore the results of Model 3.")

# Model comparison page
elif page == "Model Comparison":
    st.title("Model Comparison")
    st.write("Compare the general performance of different models.")

    X_train, X_test, y_train, y_test, features = get_data()

    # Multiple Linear Regression cross-validation
    lr_cv = cv.evaluate_model_cv(
        LinearRegression(),
        X_train,
        y_train
    )

    st.subheader("Multiple Linear Regression")

    lr_average = lr_cv.mean()

    col1, col2, col3 = st.columns(3)

    col1.metric("Average MAE", f"{lr_average['MAE']:.2f}")
    col2.metric("Average RMSE", f"{lr_average['RMSE']:.2f}")
    col3.metric("Average R²", f"{lr_average['R2']:.3f}")

    st.subheader("Individual Fold Results")
    st.dataframe(lr_cv, use_container_width=True)

    # Model 2 cross-validation

    # Model 3 cross-validation

