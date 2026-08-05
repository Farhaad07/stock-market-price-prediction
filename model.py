import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load Dataset
df = pd.read_csv(r"D:\Farhaad\stock-market-price-prediction\ADANIPORTS.csv")

# Handle Missing Values
df.fillna(method='ffill', inplace=True)

# Features and Target
X = df[['Open','High','Low','Volume']]
y = df['Close']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Create Model
model = LinearRegression()

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
print("MAE :", mean_absolute_error(y_test, y_pred))
print("MSE :", mean_squared_error(y_test, y_pred))
print("R2 Score :", r2_score(y_test, y_pred))

# New Prediction
new_data = [[180,185,178,250000]]

prediction = model.predict(new_data)

print("Predicted Close Price:", prediction[0])