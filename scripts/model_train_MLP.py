import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

# Get absolute path to 'asl_data.csv'
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(BASE_DIR, "data", "asl_data.csv")

# Load data
df = pd.read_csv(DATA_FILE)

# Separate features and labels
X = df.drop('label', axis=1)
y = df['label']

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train MLP model
model = MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, activation='relu', solver='adam')
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")

# Save the model
MODEL_PATH = os.path.join(BASE_DIR, "models", "asl_model.pkl")
joblib.dump(model, MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")
