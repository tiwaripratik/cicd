import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
 
# 1. Load the Iris dataset
# scikit-learn ships this dataset built in, so no download or external file is required. It returns 150 samples, 4 numeric features, and 3 target classes (setosa, versicolor, virginica).
iris = load_iris()
X, y = iris.data, iris.target
 
# 2. Split into training and test sets
# stratify=y keeps the 3 species balanced between the two sets.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
 
# 3. Train a Random Forest classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
 
# 4. Evaluate on the held-out test set
accuracy = accuracy_score(y_test, model.predict(X_test))
print(f"Model trained. Test accuracy: {accuracy:.2f}")
# 5. Save the model together with its class names
# Saving target_names alongside the model means app.py can translate a numeric prediction (0/1/2) back into a species name ("setosa", "versicolor", "virginica") without having to hardcode that mapping separately and risk it drifting out of sync with the model.
joblib.dump(
    {"model": model, "target_names": iris.target_names.tolist()},
    "iris_model.pkl",
)
print("Model saved as iris_model.pkl")