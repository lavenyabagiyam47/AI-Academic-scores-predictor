import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# STEP 1: Create student dataset

data = {
    "Study_Hours": [2, 3, 4, 5, 6, 7, 1, 8, 4, 5, 6, 3],
    "Attendance": [60, 65, 70, 75, 80, 90, 50, 95, 72, 78, 85, 68],
    "Previous_Marks": [50, 55, 60, 65, 70, 80, 45, 90, 62, 68, 75, 58],
    "Sleep_Hours": [6, 7, 7, 8, 7, 8, 5, 8, 6, 7, 8, 6],
    "Assignment_Score": [5, 10, 12, 15, 17, 20, 22, 25, 30, 35, 38, 40],
    "Final_Marks": [48, 53, 60, 65, 72, 85, 40, 92, 63, 70, 82, 54]
}

df = pd.DataFrame(data)

print("Student Dataset:")
print(df)
# STEP 2: Prepare input and output data

# Input features
X = df[[
    "Study_Hours",
    "Attendance",
    "Previous_Marks",
    "Sleep_Hours",
    "Assignment_Score"
]].to_numpy(dtype=float)

# Target variable
y = df["Final_Marks"].to_numpy(dtype=float)

print("\nInput data shape:", X.shape)
print("Output data shape:", y.shape)

# Split data into training and testing sets
np.random.seed(42)

indices = np.random.permutation(len(X))

train_size = int(0.75 * len(X))

train_indices = indices[:train_size]
test_indices = indices[train_size:]

X_train = X[train_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_test = y[test_indices]

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# STEP 3: Build Linear Regression from scratch

# Add a column of 1s for the intercept
X_train_bias = np.column_stack((np.ones(len(X_train)), X_train))

# Calculate model coefficients using least squares
coefficients = np.linalg.lstsq(
    X_train_bias, y_train, rcond=None
)[0]

# Display coefficients
print("\nModel Training Completed!")
print("Intercept:", coefficients[0])
print("Feature coefficients:", coefficients[1:])

# STEP 4: Feature Coefficient Analysis
feature_names = [
    "Study Hours",
    "Attendance",
    "Previous Marks",
    "Sleep Hours",
    "Assignment Score"
]

print("\n===== FEATURE COEFFICIENT ANALYSIS =====")

for name, value in zip(feature_names, coefficients[1:]):
    print(name, ":", round(value, 3))

# Predict marks for testing data
X_test_bias = np.column_stack((np.ones(len(X_test)), X_test))
y_pred = X_test_bias @ coefficients

print("\nActual Marks:", y_test)
print("Predicted Marks:", np.round(y_pred, 2))

#STEP 5: Model Evaluation

# Mean Absolute Error
mae = np.mean(np.abs(y_test - y_pred))

# Mean Squared Error
mse = np.mean((y_test - y_pred) ** 2)

# R2 Score
ss_res = np.sum((y_test - y_pred) ** 2)
ss_total = np.sum((y_test - np.mean(y_test)) ** 2)

r2 = 1 - (ss_res / ss_total)

print("\nMODEL EVALUATION")
print("----------------------")
print("Mean Absolute Error:", round(mae, 2))
print("Mean Squared Error:", round(mse, 2))
print("R2 Score:", round(r2, 4))

print("\n===== MODEL PERFORMANCE COMPARISON =====")

# Calculate average training marks
average_score = np.mean(y_train)

# Predict using average score
baseline_predictions = np.full(len(y_test), average_score)

# Calculate baseline MAE
baseline_mae = np.mean(
    np.abs(y_test - baseline_predictions)
)

print("Linear Regression MAE:", round(mae, 2))
print("Average Score Baseline MAE:", round(baseline_mae, 2))

if mae < baseline_mae:
    print("Result: Linear Regression performs better!")
else:
    print("Result: Average baseline performs better.")

# STEP 7: Visualize Model Predictions

plt.figure(figsize=(8, 5))

plt.scatter(
    y_test, y_pred,
    color="blue",
    s=100,
    label="Predicted Marks"
)

min_marks = min(np.min(y_test), np.min(y_pred))
max_marks = max(np.max(y_test), np.max(y_pred))

plt.plot(
    [min_marks, max_marks],
    [min_marks, max_marks],
    color="red",
    linestyle="--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.title("Actual vs Predicted Student Marks")
plt.legend()
plt.grid(True)

plt.show(block=False)
plt.pause(1)
plt.close()


# STEP 8: NEW STUDENT SCORE PREDICTION

print("\n===== STUDENT SCORE PREDICTOR =====")

study_hours = float(input("Study hours per day: "))
attendance = float(input("Attendance percentage: "))
previous_marks = float(input("Previous marks: "))
sleep_hours = float(input("Sleep hours: "))
assignment_score = float(input("Assignment score(out of 40): "))

if not (0 <= study_hours <= 24):
    raise ValueError("Study hours must be between 0 and 24.")

if not (0 <= attendance <= 100):
    raise ValueError("Attendance must be between 0 and 100.")

if not (0 <= previous_marks <= 100):
    raise ValueError("Previous marks must be between 0 and 100.")

if not (0 <= sleep_hours <= 24):
    raise ValueError("Sleep hours must be between 0 and 24.")

if not (0 <= assignment_score <= 40):
    raise ValueError("Assignment score must be between 0 and 40.")

print("Input validation successful!")

# Prepare student input
student_data = np.array([[
    study_hours,
    attendance,
    previous_marks,
    sleep_hours,
    assignment_score
]])
# Add intercept column
student_data_bias = np.column_stack((
    np.ones(len(student_data)),
    student_data
))

# Calculate prediction using trained coefficients
prediction = student_data_bias @ coefficients

# Restrict score between 0 and 100
prediction = np.clip(prediction, 0, 100)

print("\n===== PREDICTION RESULT =====")
print("Predicted Academic Score:", round(prediction[0], 2))


    
