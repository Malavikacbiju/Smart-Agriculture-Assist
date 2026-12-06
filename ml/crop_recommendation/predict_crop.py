import pandas as pd
import joblib

# Function to get numerical input within a valid range
def get_input(message, minimum, maximum):
    while True:
        try:
            value = float(input(message))

            if minimum <= value <= maximum:
                return value
            else:
                print(f"Please enter a value between {minimum} and {maximum}.")

        except ValueError:
            print("Invalid input! Please enter a number.")

model = joblib.load("../../models/crop_recommendation/crop_model.pkl")

print("Crop recommendation model loaded successfully!")

# Get soil and weather inputs within valid ranges
N = get_input("Enter Nitrogen value: ", 0, 140)
P = get_input("Enter Phosphorus value: ", 5, 145)
K = get_input("Enter Potassium value: ", 5, 205)
temperature = get_input("Enter Temperature: ", 8, 44)
humidity = get_input("Enter Humidity: ", 14, 100)
ph = get_input("Enter pH value: ", 3, 10)
rainfall = get_input("Enter Rainfall value: ", 20, 300)

# Arrange the user inputs in a DataFrame
sample_data = pd.DataFrame(
    [[N, P, K, temperature, humidity, ph, rainfall]],
    columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
)
# Predict the suitable crop
prediction = model.predict(sample_data)

# Display farmer-friendly crop recommendation
recommended_crop = prediction[0]

print("\n" + "=" * 40)
print("       SMART AGRICULTURE ASSIST")
print("=" * 40)

print("\nRecommended Crop:", recommended_crop.capitalize())

print("\nBased on the soil and weather values you provided.")
print("=" * 40)