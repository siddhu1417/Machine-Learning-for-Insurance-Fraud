import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# 1. Create a Synthetic Dataset
np.random.seed(42)
data_size = 1000

data = {
    'claim_amount': np.random.randint(500, 50000, data_size),
    'past_claims': np.random.randint(0, 5, data_size),
    'policy_type': np.random.choice([0, 1, 2], data_size), # 0: Basic, 1: Silver, 2: Gold
    'age_of_driver': np.random.randint(18, 80, data_size),
    'is_fraud': np.random.choice([0, 1], data_size, p=[0.9, 0.1]) # 10% fraud rate
}

df = pd.DataFrame(data)

# 2. Preprocessing
X = df.drop('is_fraud', axis=1)
y = df['is_fraud']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Model Training (Random Forest)
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# 4. Evaluation
predictions = model.predict(X_test)
print("Confusion Matrix:\n", confusion_matrix(y_test, predictions))
print("\nClassification Report:\n", classification_report(y_test, predictions))
