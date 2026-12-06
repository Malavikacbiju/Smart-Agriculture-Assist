
import pandas as pd

# Read the crop recommendation dataset
data = pd.read_csv("../../datasets/crop_recommendation/Crop_recommendation.csv")

# Display the first 5 rows
print("First 5 rows of the dataset:")
print(data.head())


# Display the number of rows and columns
print("\nDataset shape:")
print(data.shape)

# Display all column names
print("\nColumn names:")
print(data.columns)

# Display dataset information
print("\nDataset information:")
data.info()


# Check missing values
print("\nMissing values:")
print(data.isnull().sum())

# Check duplicate records
print("\nNumber of duplicate records:")
print(data.duplicated().sum())

# Display all unique crop types
print("\nAvailable crop types:")
print(data['label'].unique())

# Count the number of different crop types
print("\nNumber of crop types:")
print(data['label'].nunique())

# Count the records for each crop
print("\nRecords for each crop:")
print(data['label'].value_counts())

# Display statistical information about numerical columns
print("\nStatistical summary:")
print(data.describe().to_string())

# Separate input features and target
X = data.drop('label', axis=1)
y = data['label']

# Display input features
print("\nInput features:")
print(X.head())

# Display target values
print("\nTarget values:")
print(y.head())

# Check the dimensions of input and target
print("\nInput features shape:")
print(X.shape)

print("\nTarget shape:")
print(y.shape)

from sklearn.model_selection import train_test_split

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display the dataset sizes
print("\nTraining and testing dataset sizes:")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)