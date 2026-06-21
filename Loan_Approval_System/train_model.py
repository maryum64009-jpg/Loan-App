import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import joblib


# Load dataset
data = pd.read_csv("loan_data.csv")


# Encode categorical data
encoder = LabelEncoder()

for column in data.columns:
    if data[column].dtype == "object":
        data[column] = encoder.fit_transform(data[column])


# Features & target
X = data.drop("Loan_Status", axis=1)
y = data["Loan_Status"]


# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ✅ SCALING (VERY IMPORTANT FIX)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


models = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(),
    "SVM": SVC(kernel="linear"),
    "Random Forest": RandomForestClassifier(),
    "Gradient Boosting": GradientBoostingClassifier()
}


results = []

for name, model in models.items():
    print("\nTraining:", name)

    model.fit(X_train, y_train)
    prediction = model.predict(X_test)

    results.append([
        name,
        accuracy_score(y_test, prediction),
        precision_score(y_test, prediction, zero_division=0),
        recall_score(y_test, prediction, zero_division=0),
        f1_score(y_test, prediction, zero_division=0)
    ])


comparison = pd.DataFrame(results, columns=[
    "Model", "Accuracy", "Precision", "Recall", "F1 Score"
])

print("\nMODEL COMPARISON")
print(comparison)


best_model_name = comparison.loc[comparison["Accuracy"].idxmax(), "Model"]
best_model = models[best_model_name]

joblib.dump(
    {
        "model": best_model,
        "scaler": scaler
    },
    "loan_prediction_pipeline.pkl"
)

print("\nBest Model:", best_model_name)
print("Model saved successfully")