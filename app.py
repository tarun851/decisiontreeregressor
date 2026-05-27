import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.preprocessing import StandardScaler

from sklearn.tree import (
    DecisionTreeRegressor,
    plot_tree
)

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

# =========================================
# PAGE CONFIG
# =========================================

st.set_page_config(
    page_title="Decision Tree Regressor",
    page_icon="🌳",
    layout="wide"
)

# =========================================
# CUSTOM CSS
# =========================================

st.markdown("""
<style>

.main {
    background-color: #0E1117;
    color: white;
}

h1, h2, h3 {
    color: #00F5FF;
}

.stButton>button {
    background-color: #00F5FF;
    color: black;
    border-radius: 8px;
    border: none;
    padding: 8px 18px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# =========================================
# TITLE
# =========================================

st.title("🌳 Decision Tree Regressor")

st.markdown("---")

# =========================================
# LOAD DATASET
# =========================================

data = fetch_california_housing()

x = data.data
y = data.target

features = data.feature_names

df = pd.DataFrame(
    x,
    columns=features
)

df['Price'] = y

# =========================================
# DATA PREVIEW
# =========================================

st.subheader("📊 Dataset Preview")

st.dataframe(df.head())

# =========================================
# CORRELATION MATRIX
# =========================================

st.subheader("📌 Correlation Matrix")

corr = df.corr()

fig_corr, ax_corr = plt.subplots(
    figsize=(7,4)
)

sns.heatmap(
    corr,
    annot=True,
    cmap='coolwarm',
    fmt='.2f',
    ax=ax_corr
)

ax_corr.set_title("Correlation Heatmap")

st.pyplot(fig_corr)

# =========================================
# SCATTER PLOT
# =========================================

st.subheader("📈 Data Visualization")

fig2, ax2 = plt.subplots(
    figsize=(5,3)
)

ax2.scatter(
    df['MedInc'],
    df['Price'],
    alpha=0.5
)

ax2.set_xlabel("Median Income")

ax2.set_ylabel("House Price")

ax2.set_title("Income vs House Price")

st.pyplot(fig2)

# =========================================
# OUTLIER REMOVAL
# =========================================

cleaned_df = df.copy()

for i in cleaned_df.columns:

    q1 = cleaned_df[i].quantile(0.25)

    q3 = cleaned_df[i].quantile(0.75)

    iqr = q3 - q1

    lower_limit = q1 - 1.5 * iqr

    upper_limit = q3 + 1.5 * iqr

    cleaned_df = cleaned_df[
        (cleaned_df[i] >= lower_limit) &
        (cleaned_df[i] <= upper_limit)
    ]

# =========================================
# FEATURES & TARGET
# =========================================

x = cleaned_df.drop(
    'Price',
    axis=1
)

y = cleaned_df['Price']

# =========================================
# TRAIN TEST SPLIT
# =========================================

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================
# FEATURE SCALING
# =========================================

scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)

x_test = scaler.transform(x_test)

# =========================================
# MODEL
# =========================================

model = DecisionTreeRegressor()

# =========================================
# PARAMETERS
# =========================================

params = {

    'criterion': [
        'squared_error',
        'friedman_mse'
    ],

    'max_depth': [
        3,5,7,9
    ],

    'min_samples_split': [
        2,4,6
    ],

    'min_samples_leaf': [
        1,2,3
    ]

}

# =========================================
# GRIDSEARCHCV
# =========================================

grid = GridSearchCV(

    estimator=model,

    param_grid=params,

    cv=5,

    scoring='r2',

    n_jobs=-1

)

grid.fit(
    x_train,
    y_train
)

# =========================================
# BEST MODEL
# =========================================

best_model = grid.best_estimator_

# =========================================
# PREDICTIONS
# =========================================

y_pred = best_model.predict(
    x_test
)

# =========================================
# METRICS
# =========================================

r2 = r2_score(
    y_test,
    y_pred
)

mse = mean_squared_error(
    y_test,
    y_pred
)

mae = mean_absolute_error(
    y_test,
    y_pred
)

# =========================================
# MODEL PERFORMANCE
# =========================================

st.subheader("📊 Model Performance")

m1, m2, m3 = st.columns(3)

with m1:

    st.metric(
        "R² Score",
        round(r2, 4)
    )

with m2:

    st.metric(
        "MSE",
        round(mse, 4)
    )

with m3:

    st.metric(
        "MAE",
        round(mae, 4)
    )

# =========================================
# BEST PARAMETERS
# =========================================

st.subheader("⚙️ Best Parameters")

st.write(
    grid.best_params_
)

# =========================================
# FEATURE IMPORTANCE
# =========================================

st.subheader("🌟 Feature Importance")

importance = pd.DataFrame({

    'Feature': x.columns,

    'Importance': best_model.feature_importances_

})

fig_imp, ax_imp = plt.subplots(
    figsize=(6,3)
)

sns.barplot(

    data=importance,

    x='Importance',

    y='Feature',

    ax=ax_imp

)

ax_imp.set_title(
    "Feature Importance"
)

st.pyplot(fig_imp)

# =========================================
# DECISION TREE VISUALIZATION
# =========================================

st.subheader("🌳 Decision Tree Visualization")

fig_tree, ax_tree = plt.subplots(
    figsize=(18,8)
)

plot_tree(

    best_model,

    feature_names=x.columns,

    filled=True,

    rounded=True,

    fontsize=7,

    max_depth=3,

    ax=ax_tree

)

st.pyplot(fig_tree)

# =========================================
# ACTUAL VS PREDICTED
# =========================================

st.subheader("📉 Actual vs Predicted")

fig3, ax3 = plt.subplots(
    figsize=(5,3)
)

ax3.scatter(
    y_test,
    y_pred,
    alpha=0.6
)

ax3.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color='red'
)

ax3.set_xlabel(
    "Actual"
)

ax3.set_ylabel(
    "Predicted"
)

ax3.set_title(
    "Actual vs Predicted"
)

st.pyplot(fig3)

# =========================================
# ERROR DISTRIBUTION
# =========================================

st.subheader("🔥 Error Distribution")

errors = y_test - y_pred

fig4, ax4 = plt.subplots(
    figsize=(5,3)
)

sns.histplot(
    errors,
    bins=25,
    kde=True,
    ax=ax4
)

ax4.set_title(
    "Prediction Errors"
)

st.pyplot(fig4)

# =========================================
# USER INPUT
# =========================================

st.markdown("---")

st.subheader("🏡 Predict House Price")

c1, c2 = st.columns(2)

with c1:

    MedInc = st.slider(
        "Median Income",
        0.0,
        15.0,
        3.5
    )

    HouseAge = st.slider(
        "House Age",
        1.0,
        60.0,
        25.0
    )

    AveRooms = st.slider(
        "Average Rooms",
        1.0,
        15.0,
        5.0
    )

    AveBedrms = st.slider(
        "Average Bedrooms",
        1.0,
        5.0,
        1.0
    )

with c2:

    Population = st.slider(
        "Population",
        1.0,
        10000.0,
        1000.0
    )

    AveOccup = st.slider(
        "Average Occupancy",
        1.0,
        10.0,
        3.0
    )

    Latitude = st.slider(
        "Latitude",
        32.0,
        42.0,
        34.0
    )

    Longitude = st.slider(
        "Longitude",
        -125.0,
        -114.0,
        -118.0
    )

# =========================================
# INPUT DATA
# =========================================

input_df = pd.DataFrame([[
    MedInc,
    HouseAge,
    AveRooms,
    AveBedrms,
    Population,
    AveOccup,
    Latitude,
    Longitude
]], columns=x.columns)

# =========================================
# SCALE INPUT
# =========================================

input_scaled = scaler.transform(
    input_df
)

# =========================================
# PREDICTION
# =========================================

prediction = best_model.predict(
    input_scaled
)

# =========================================
# BUTTON
# =========================================

if st.button("Predict Price"):

    st.success(
        f"🏠 Predicted House Price: ${prediction[0] * 100000:.2f}"
    )