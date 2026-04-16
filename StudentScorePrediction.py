#%%
# Step 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Step 2: Upload dataset
from google.colab import files
uploaded = files.upload()

# Step 3: Load dataset
data = pd.read_csv('student_scores_large.csv')

print("Dataset Preview:")
print(data.head())

# Step 4: Define variables
X = data[['Hours']]
y = data['Scores']

# Step 5: Split dataset
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Train model
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train, y_train)

# Step 7: Accuracy
from sklearn.metrics import r2_score
y_pred = model.predict(X_test)
print("\nAccuracy (R2 Score):", r2_score(y_test, y_pred))

# Step 8: Graph
plt.scatter(X, y)
plt.plot(X, model.predict(X))
plt.title("Hours vs Scores")
plt.xlabel("Study Hours")
plt.ylabel("Score")
plt.show()

# Step 9: USER INPUT 🔥
hours = float(input("\nEnter study hours: "))

# Step 10: Prediction
predicted_score = model.predict([[hours]])

print(f"\nPredicted Score for {hours} hours is: {predicted_score[0]:.2f}")
