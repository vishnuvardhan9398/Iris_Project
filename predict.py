import joblib
import numpy as np
from sklearn.datasets import load_iris

iris = load_iris()

# Load model + scaler
model = joblib.load("models/iris_model.pkl")
scaler = joblib.load("models/scaler.pkl")

class_names = iris.target_names


def predict_species(features):
    features = np.array(features).reshape(1, -1)
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)
    return class_names[prediction[0]]


print("\n===== IRIS FLOWER CLASSIFIER =====")

print("\nEnter values for prediction:")
print("(Sepal Length, Sepal Width, Petal Length, Petal Width)")

while True:

    try:
        sl = float(input("\nSepal Length: "))
        sw = float(input("Sepal Width: "))
        pl = float(input("Petal Length: "))
        pw = float(input("Petal Width: "))

        result = predict_species([sl, sw, pl, pw])

        print("\nPredicted Species:", result)

    except ValueError:
        print("Invalid input! Please enter numeric values.")
        continue

    again = input("\nPredict again? (y/n): ").lower()

    if again != "y":
        print("\nExiting Iris Classifier...")
        break