
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# =====================================
# STEP 1: LOAD DATASET
# =====================================

data = pd.read_csv("dataset/crowd_data.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)


# Check required columns

required_columns = [
    "stop_name",
    "day",
    "time",
    "passenger_count"
]

missing_columns = [
    col for col in required_columns
    if col not in data.columns
]

if missing_columns:
    raise ValueError(
        f"Missing dataset columns: {missing_columns}"
    )


# =====================================
# STEP 2: PREPROCESS DATA
# =====================================

data = pd.get_dummies(
    data,
    columns=["stop_name", "day"]
)


# =====================================
# STEP 3: SEPARATE INPUT AND OUTPUT
# =====================================

X = data.drop("passenger_count", axis=1)

y = data["passenger_count"]


# =====================================
# STEP 4: SPLIT DATASET
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# =====================================
# STEP 5: CREATE MODEL
# =====================================

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)


# =====================================
# STEP 6: TRAIN MODEL
# =====================================

model.fit(X_train, y_train)

print("\nModel training completed!")


# =====================================
# STEP 7: MAKE PREDICTIONS
# =====================================

predictions = model.predict(X_test)


# =====================================
# STEP 8: MODEL EVALUATION
# =====================================

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(
    y_test,
    predictions
)


# =====================================
# STEP 9: DISPLAY RESULTS
# =====================================

print("\n========== MODEL EVALUATION ==========")

print("Mean Absolute Error (MAE):", round(mae, 2))

print("Root Mean Squared Error (RMSE):", round(rmse, 2))

print("R2 Score:", round(r2, 4))

print("R2 Percentage:", round(r2 * 100, 2), "%")

print("=======================================")


# =====================================
# STEP 10: SAVE MODEL AND COLUMNS
# =====================================

os.makedirs("model", exist_ok=True)

joblib.dump(
    model,
    "model/crowd_model.pkl"
)

joblib.dump(
    list(X.columns),
    "model/model_columns.pkl"
)


# =====================================
# STEP 11: SAVE EVALUATION METRICS
# =====================================

metrics = {
    "mae": round(float(mae), 2),
    "rmse": round(float(rmse), 2),
    "r2_score": round(float(r2), 4),
    "r2_percentage": round(float(r2 * 100), 2)
}

joblib.dump(
    metrics,
    "model/model_metrics.pkl"
)


print("\nModel saved successfully!")

print("Model columns saved successfully!")

print("Evaluation metrics saved successfully!")


