import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix


# Load the crop recommendation dataset
data = pd.read_csv("../../datasets/crop_recommendation/Crop_recommendation.csv")

# Display the dataset shape
print("Dataset shape:", data.shape)

# Separate input features and target
X = data.drop('label', axis=1)
y = data['label']

# Display their shapes
print("Input features:", X.shape)
print("Target:", y.shape)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display the sizes
print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)

# Create the Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

print("\nRandom Forest model created successfully!")

# Train the Random Forest model
model.fit(X_train, y_train)

print("\nModel training completed successfully!")

# Make predictions using testing data
y_pred = model.predict(X_test)

# Display the first 10 predictions
print("\nFirst 10 predicted crops:")
print(y_pred[:10])

# Calculate model accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

# Generate classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)
# Display feature importance
importance = model.feature_importances_

for feature, score in zip(X.columns, importance):
    print(feature, ":", score)

# Create feature importance bar chart
plt.figure(figsize=(10, 6))

plt.bar(X.columns, importance)

plt.title("Crop Recommendation - Feature Importance")
plt.xlabel("Soil and Weather Features")
plt.ylabel("Importance Score")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("feature_importance.png")
plt.show()


# Save the trained model
joblib.dump(model, "../../models/crop_recommendation/crop_model.pkl")

print("\nModel saved successfully!")
# Load the saved model
loaded_model = joblib.load("../../models/crop_recommendation/crop_model.pkl")

print("\nSaved model loaded successfully!")

# Sample soil and weather data
sample_data = pd.DataFrame(
    [[90, 42, 43, 20.87, 82.00, 6.50, 202.93]],
    columns=X.columns
)
# Predict the suitable crop
prediction = loaded_model.predict(sample_data)

print("\nRecommended crop:", prediction[0])