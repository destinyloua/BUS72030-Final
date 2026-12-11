import streamlit as st
import pandas as pd
import linear_regression as lr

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
        "Model 3"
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
        "Can we predict the next air pollution level using " \
        "the current air pollution level and weather conditions? "
    )

# Multiple Linear Regression page
elif page == "Multiple Linear Regression":
    st.title("Multiple Linear Regression")
    st.write("Explore the results of the Multiple Linear Regression model.")

    mae, rmse, r2, y_test, pred, coef = lr.run_model()
    
    # Display evaluation metrics
    st.subheader("Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", f"{mae:.2f}")
    col2.metric("RMSE", f"{rmse:.2f}")
    col3.metric("R²", f"{r2:.2f}")

    st.caption(
        "MAE: interpret this"
    )

    st.caption(
        "RMSE: interpret this"
    )

    st.caption(
        "R²: interpret this"
    )

    # Display visuals 
    st.subheader("Actual vs. Predicted Pollution")

    chart_data = pd.DataFrame({
        "Actual Pollution": y_test.values[:500],
        "Predicted Pollution": pred[:500]
    })

    st.line_chart(chart_data)
    st.write(
        "This chart compares the actual pollution levels with the values "
        "predicted by the Multiple Linear Regression model. "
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
