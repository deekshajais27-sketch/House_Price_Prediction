import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Load dataset
df = pd.read_csv("house_prices.csv")

print("Dataset:")
print(df.head())

# Features and Target
X = df[['area']]
y = df['price']

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model Training
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

print("\nPredicted Prices:")
print(predictions)

print("\nMean Absolute Error:")
print(mean_absolute_error(y_test, predictions))

# Custom Prediction
new_area = [[2400]]
predicted_price = model.predict(new_area)

print("\nPredicted price for 2400 sq ft house:")
print(predicted_price[0])