import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# Load dataset
df = pd.read_csv("dataset/stock.csv")

# Select required columns
df = df[["Open", "High", "Low", "Volume", "Close"]]

# Remove missing values
df.dropna(inplace=True)

# Features and target
X = df[["Open", "High", "Low", "Volume"]]
y = df["Close"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create models
linear_model = LinearRegression()
decision_tree_model = DecisionTreeRegressor(random_state=42)
random_forest_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train models
linear_model.fit(X_train, y_train)
decision_tree_model.fit(X_train, y_train)
random_forest_model.fit(X_train, y_train)

# Predictions
linear_pred = linear_model.predict(X_test)
decision_pred = decision_tree_model.predict(X_test)
random_pred = random_forest_model.predict(X_test)

# Evaluation
print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print("\nLinear Regression")
print("R2 Score :", r2_score(y_test, linear_pred))
print("MSE :", mean_squared_error(y_test, linear_pred))

print("\nDecision Tree")
print("R2 Score :", r2_score(y_test, decision_pred))
print("MSE :", mean_squared_error(y_test, decision_pred))

print("\nRandom Forest")
print("R2 Score :", r2_score(y_test, random_pred))
print("MSE :", mean_squared_error(y_test, random_pred))

# Save all models
joblib.dump(linear_model, "linear_model.pkl")
joblib.dump(decision_tree_model, "decision_tree_model.pkl")
joblib.dump(random_forest_model, "random_forest_model.pkl")

print("\nAll models saved successfully.")