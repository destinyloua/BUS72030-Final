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
        "Model Comparison", 
        "References"
    ]
)

# Home page
if page == "Home":
    st.title("Air Pollution Prediction")
    st.subheader("Using Weather Conditions to Predict Air Pollution Levels")
    st.write(
        "Destiny Louangsombath & Liam Cabarle"
    )

    st.subheader("Problem Definition")
    st.write(
        "The objective of this project is to predict future air pollution levels (represented " \
        "by the pollution variable) using weather and environmental factors such as temperature, " \
        "dew point, atmospheric pressure, wind direction, wind speed, snowfall, and rainfall in " \
        "Beijing, China. We will use three different algorithms to address this forecasting problem: " \
        "*Can we predict the next air pollution level using " \
        "the current air pollution level and weather conditions?* "
    )

    st.write("Dataset Source: https://www.kaggle.com/datasets/rupakroy/lstm-datasets-multivariate-univariate ")


# Multiple Linear Regression page
elif page == "Multiple Linear Regression":
    st.title("Multiple Linear Regression")
    st.write("Explore the results of the Multiple Linear Regression model.")
    st.write("Multiple linear regression is a supervised machine learning algorithm that "
    "is used for predicting a continuous outcome based on multiple independent variables "
    "(Geeks for geeks, 2025) . In this project, the independent variables are the weather " \
    "conditions, while the outcome (dependent variable) is the pollution level for the next hour. " \
    "This model assumes that the relationship between the weather conditions and the predicted " \
    "pollution is linear (Geeks for geeks, 2025). Our web app also displays the regression " \
    "coefficients on the dedicated multiple linear regression page. "
    )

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

# KNN page
elif page == "KNN":
    st.title("K Nearest-Neighbour Regression")
    st.write("Explore the results of the KNN model.")
    st.write("The KNN is a supervised learning algorithm that is non-parametric, meaning " \
    "it does not assume that the data follows a specific mathematical formula or distribution. "
    "(Team, 2026) This algorithm uses proximity to make predictions about the grouping of a data " \
    "point. (Kavlakoglu, 2021) In our project, we used the environmental variables and the pollution " \
    "level as predictors. The KNN looks at historical observations with similar weather conditions " \
    "to predict future air pollution conditions."
    )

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

    st.subheader("Scaling for KNN")
    st.write(
        "StandardScaler (scikitlearn) was used to scale the predictor variables "
        "before calculating distances. This ensures fair nearest-neighbor comparisons."
    )

# Random Forest page
elif page == "Random Forest":
    st.title("Random Forest Regression")
    st.write("Explore the results of the Random Forest Regression model")
    st.write("Random forest regression is a supervised machine learning algorithm that creates " \
    "multiple random decision trees and combines the outputs to create a continuous prediction "
    "(Maddula, 2026). It takes the average output from the trees instead of relying on a single " \
    "model (Maddula, 2026). In this project, we created 100 random decision trees for the model " \
    "to learn historical patterns from. Although this algorithm generates random decsion trees, " \
    "the chronological order of the training and testing data is preserved. It is strictly learning " \
    "relationships between the inputs (independent variables) and the target values."
    )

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

    st.subheader("Scaling for Random Forest")
    st.write(
        "StandardScaler (scikitlearn) was used to scale and standarize the predictor variables "
    )


# Model comparison page
elif page == "Model Comparison":
    st.title("Model Comparison")
    st.write("Compare the cross-validation performance of different models.")
    st.write("The following cross validation results were obtained by training and validating " \
    "each model over 5 folds. Therefore, the results represent their average scores and may differ " \
    "from the model performance evaluations on their individual web pages.")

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

    # Result interpretations
    st.subheader("Conclusion")
    st.write("**MAE**: The Multiple Linear Regression model had the lowest MAE with 14.15. A lower " \
        "MAE suggests a lower absolute miss, meaning the predictions are closer to the actual outcomes."
        )

    st.write("**RMSE**: The Multiple Linear Regression model had the lowest RMSE with ~26.53. A lower " \
        "RMSE suggests a smaller average distance between predicted and actual outcomes, meaning the model" \
        "fits the data better."
        )

    st.write("**R²**: The Multiple Linear Regression model had the highest R² with ~0.92. A higher " \
        "R² suggests that the model explains 92% of the variation and the model is generally a good fit."
        )

    st.write("Overall, the Multiple Linear Regression model appears to be the most accurate model out of " \
        "the three we experimented with in this project. "
        )

# Project references and resources 
elif page == "References":
    st.title("References")
    st.write(
        "Belcic, I., & Stryker, C. (2025, September 12). What is supervised learning? Retrieved from IBM: https://www.ibm.com/think/topics/supervised-learning  \n\n" \
        "Boeckmann, C. (2026, August 18). What Is Dewpoint? The Real Reason Air Feels Hot and Sticky. Retrieved from Almanac: https://www.almanac.com/dewpoint  \n\n" \
        "Geeks for geeks. (2025, July 23). Multiple Linear Regression With scikit-learn. Retrieved from geeks for geeks: https://www.geeksforgeeks.org/machine-learning/multiple-linear-regression-with-scikit-learn/  \n\n" \
        "Geeks for geeks. (2025, July 23). Normalization and Scaling. Retrieved from geeks for geeks: https://www.geeksforgeeks.org/data-analysis/normalization-and-scaling/  \n\n" \
        "Government of Canada. (2025, May 16). Infographic: What is fine particulate matter (PM2.5)? Retrieved from Canada.ca: https://www.canada.ca/en/health-canada/services/publications/healthy-living/infographic-fine-particulate-matter.html  \n\n" \
        "Grier, C. L. (2026, October 17). How Does Wind Impact Air Quality? Retrieved from Ecologic Life: https://ecologiclife.com/how-does-wind-impact-air-quality.html#google_vignette  \n\n" \
        "Kavlakoglu, E. (2021, October 4). What is the k-nearest neighbors (KNN) algorithm? Retrieved from IBM: https://www.ibm.com/think/topics/knn  \n\n" \
        "Maddula, S. (2026, June 17). Random Forest Regression: A Complete Guide. Retrieved from datacamp: https://www.datacamp.com/tutorial/random-forest-regression  \n\n" \
        "Team, S. F. (2026, July 20). Parametric vs Nonparametric Tests: How to Choose. Retrieved from Statistics Fundamentals: https://statisticsfundamentals.com/hypothesis-testing/parametric-vs-nonparametric-tests/  \n\n" \
        "Tian, X., Cui, K., Sheu, H.-L., Hsieh, Y.-K., & Yu, F. (2021, August). Effects of Rain and Snow on the Air Quality Index, PM2.5 Levels, and Dry Deposition Flux of PCDD/Fs. Aerosol and Air Quality Research, 21(8), 210158. doi:10.4209/aaqr.210158  \n\n" \
        "University Corporation for Atmospheric Research. (n.d.). How Weather Affects Air Quality. Retrieved from UCAR Center for Science Education: https://scied.ucar.edu/learning-zone/air-quality/how-weather-affects-air-quality   \n\n" \
        "University Corporation for Atmospheric Research. (n.d.). The Highs and Lows of Air Pressure. Retrieved from UCAR Center for Science Education: https://scied.ucar.edu/learning-zone/how-weather-works/highs-and-lows-air-pressure  \n\n" \
    )

