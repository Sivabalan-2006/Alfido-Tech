# ai_model.py
# ----------------------------
# AI Model using Pandas + Scikit-Learn
# Task: Predict student performance (Pass/Fail)
# ----------------------------

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# --- 1️⃣ Load Dataset ---
print("📂 Loading dataset...")
data = pd.read_csv("student_data.csv")

print("\n📊 First 5 rows of dataset:")
print(data.head())

# --- 2️⃣ Prepare Data ---
X = data[['Hours_Studied', 'Attendance', 'Sleep_Hours', 'Previous_Marks']]
y = data['Result']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 3️⃣ Build & Train AI Model ---
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)   # <-- AI learning happens here

# --- 4️⃣ Evaluate Model ---
y_pred = model.predict(X_test)

print("\n✅ Model Accuracy: {:.2f}%".format(accuracy_score(y_test, y_pred) * 100))
print("\n📈 Classification Report:")
print(classification_report(y_test, y_pred))

print("🧮 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# --- 5️⃣ Interactive Prediction ---
print("\n🎯 Let's test a new student's performance:")

try:
    hours_studied = float(input("Enter Hours Studied: "))
    attendance = float(input("Enter Attendance Percentage: "))
    sleep_hours = float(input("Enter Average Sleep Hours: "))
    previous_marks = float(input("Enter Previous Marks: "))

    new_student = [[hours_studied, attendance, sleep_hours, previous_marks]]
    prediction = model.predict(new_student)

    print(f"\n✅ Predicted Result for the new student: {prediction[0]}")
except Exception as e:
    print(f"⚠️ Error: {e}")
