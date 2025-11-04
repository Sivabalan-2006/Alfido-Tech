# -------------------------------------------------------------
# Task 2: Machine Learning Model
# Compare Decision Tree and Logistic Regression
# -------------------------------------------------------------

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(42)
data = pd.DataFrame({
    'Hours_Studied': np.random.randint(1, 10, 50),
    'Attendance': np.random.randint(50, 100, 50),
    'Sleep_Hours': np.random.randint(5, 9, 50),
    'Previous_Marks': np.random.randint(30, 90, 50)
})

data['Result'] = np.where(
    (data['Hours_Studied'] > 4) & (data['Attendance'] > 70) & (data['Previous_Marks'] > 50),
    'Pass', 'Fail'
)

print("📘 Sample Data:\n", data.head(), "\n")

data['Result'] = data['Result'].map({'Pass': 1, 'Fail': 0})

X = data[['Hours_Studied', 'Attendance', 'Sleep_Hours', 'Previous_Marks']]
y = data['Result']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

#Decision Tree Model
tree_model = DecisionTreeClassifier(criterion='entropy', random_state=42)
tree_model.fit(X_train, y_train)
tree_pred = tree_model.predict(X_test)

tree_acc = accuracy_score(y_test, tree_pred)

print("🌳 Decision Tree Results")
print("------------------------")
print("Accuracy:", round(tree_acc, 2))
print("Confusion Matrix:\n", confusion_matrix(y_test, tree_pred))
print("Classification Report:\n", classification_report(y_test, tree_pred))

#Logistic Regression Model
log_model = LogisticRegression()
log_model.fit(X_train, y_train)
log_pred = log_model.predict(X_test)

log_acc = accuracy_score(y_test, log_pred)

print("\n📈 Logistic Regression Results")
print("-------------------------------")
print("Accuracy:", round(log_acc, 2))
print("Confusion Matrix:\n", confusion_matrix(y_test, log_pred))
print("Classification Report:\n", classification_report(y_test, log_pred))

plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
sns.heatmap(confusion_matrix(y_test, tree_pred), annot=True, cmap='Greens', fmt='d')
plt.title("Decision Tree Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.subplot(1,2,2)
sns.heatmap(confusion_matrix(y_test, log_pred), annot=True, cmap='Blues', fmt='d')
plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.show()

models = ['Decision Tree', 'Logistic Regression']
accuracies = [tree_acc, log_acc]

plt.figure(figsize=(6,4))
sns.barplot(x=models, y=accuracies, palette='viridis')
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy Score")
plt.ylim(0, 1)
plt.show()

print("\n🎯 Predict Student Result (Using Best Model)")
hours = float(input("Enter Hours Studied: "))
attendance = float(input("Enter Attendance (%): "))
sleep = float(input("Enter Sleep Hours: "))
marks = float(input("Enter Previous Marks: "))

best_model = tree_model if tree_acc >= log_acc else log_model

prediction = best_model.predict([[hours, attendance, sleep, marks]])
prob = best_model.predict_proba([[hours, attendance, sleep, marks]])[0][1]

print("\nPredicted Result:", "✅ Pass" if prediction[0] == 1 else "❌ Fail")
print(f"Model Confidence: {prob*100:.2f}%")
print(f"Model Used: {'Decision Tree' if best_model == tree_model else 'Logistic Regression'}")
