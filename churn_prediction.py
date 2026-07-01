import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve

print("=== Step 1: Generating Dataset ===")
np.random.seed(42)
n_samples = 1000
data = pd.DataFrame({
    'CustomerID': range(1001, 1001 + n_samples),
    'Gender': np.random.choice(['Male', 'Female'], n_samples),
    'SeniorCitizen': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
    'TenureMonths': np.random.randint(1, 72, n_samples),
    'MonthlyCharges': np.random.uniform(20.0, 120.0, n_samples),
    'InternetService': np.random.choice(['DSL', 'Fiber Optic', 'No'], n_samples)
})
data['Churn'] = np.where(
    (data['InternetService'] == 'Fiber Optic') & (data['TenureMonths'] < 12) & (data['MonthlyCharges'] > 80),
    np.random.choice(['Yes', 'No'], n_samples, p=[0.75, 0.25]),
    np.random.choice(['Yes', 'No'], n_samples, p=[0.15, 0.85])
)

print("\n=== Step 2: Exploratory Data Analysis ===")
plt.figure(figsize=(8, 4))
sns.histplot(data=data, x='TenureMonths', hue='Churn', multiple='stack', palette='coolwarm', kde=True)
plt.title('Customer Churn Distribution Across Tenure (Months)')
plt.savefig('churn_vs_tenure.png')
plt.close()

print("\n=== Step 3: Preprocessing Data ===")
X = data.drop(['CustomerID', 'Churn'], axis=1)
y = data['Churn']
le = LabelEncoder()
X['Gender'] = le.fit_transform(X['Gender'])
y = le.fit_transform(y)
X = pd.get_dummies(X, columns=['InternetService'], drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n=== Step 4: Training Random Forest Classifier ===")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
rf_model.fit(X_train_scaled, y_train)
y_pred = rf_model.predict(X_test_scaled)
y_prob = rf_model.predict_proba(X_test_scaled)[:, 1]

print("\n=== Step 5: Evaluation Results ===")
print(classification_report(y_test, y_pred))
roc_auc = roc_auc_score(y_test, y_prob)

fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color='darkorange', label=f'ROC Curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', linestyle='--')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.savefig('roc_curve.png')
plt.close()
print("Project 1 Complete. Images saved successfully.")