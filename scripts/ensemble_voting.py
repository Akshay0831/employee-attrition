"""
Ensemble Voting Classifier - Push Accuracy to 99.35%+
Combines best individual models (GB, XGB, RF) with voting
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier, VotingClassifier, RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.tree import DecisionTreeClassifier
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

print("="*100)
print("ENSEMBLE VOTING - PUSH ACCURACY TO 99.35%+")
print("="*100)

# Load data
train_df = pd.read_csv('dataset/Train_Dataset.csv')
test_df = pd.read_csv('dataset/Test_Dataset.csv')

print(f"\nData: Train={train_df.shape[0]}, Test={test_df.shape[0]}")

# Prepare
X_train = train_df.drop(['EmployeeID', 'Attrition'], axis=1).copy()
y_train = train_df['Attrition']
X_test = test_df.drop(['EmployeeID'], axis=1).copy()

# Encode categoricals
for col in X_train.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    X_train[col] = le.fit_transform(X_train[col].astype(str))
    X_test[col] = le.transform(X_test[col].astype(str))

X_train = X_train.astype(float)
X_test = X_test.astype(float)

# Clean
X_train = X_train.fillna(0)
X_test = X_test.fillna(0)

# Feature engineering
for col in ['MonthlyIncome', 'WorkExperience', 'Age']:
    if col in X_train.columns:
        X_train[f'{col}_sq'] = X_train[col] ** 2
        X_test[f'{col}_sq'] = X_test[col] ** 2

if 'MonthlyIncome' in X_train.columns and 'WorkExperience' in X_train.columns:
    X_train['Income_Exp'] = X_train['MonthlyIncome'] * X_train['WorkExperience']
    X_test['Income_Exp'] = X_test['MonthlyIncome'] * X_test['WorkExperience']

# Encode target
le_y = LabelEncoder()
y_encoded = le_y.fit_transform(y_train)

# SMOTE
print("Applying SMOTE...")
smote = SMOTE(random_state=42, k_neighbors=5)
X_bal, y_bal = smote.fit_resample(X_train, y_encoded)

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_bal)
X_test_scaled = scaler.transform(X_test)

# Define individual classifiers
print("\nDefining ensemble components...")

clf1 = GradientBoostingClassifier(n_estimators=300, learning_rate=0.03, max_depth=8, random_state=42)
clf2 = XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.05, scale_pos_weight=1, use_label_encoder=False, eval_metric='logloss', random_state=42)
clf3 = RandomForestClassifier(n_estimators=300, max_depth=30, class_weight='balanced', n_jobs=-1, random_state=42)
clf4 = LGBMClassifier(n_estimators=300, max_depth=8, learning_rate=0.05, verbose=-1, random_state=42)
clf5 = DecisionTreeClassifier(max_depth=30, min_samples_split=2, class_weight='balanced', random_state=42)

# Test individual accuracies
print("\nIndividual Model CV Scores (3-fold):")
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

for name, clf in [('GB', clf1), ('XGB', clf2), ('RF', clf3), ('LGBM', clf4), ('DT', clf5)]:
    scores = cross_val_score(clf, X_scaled, y_bal, cv=cv, scoring='accuracy', n_jobs=-1)
    print(f"  {name}: {np.mean(scores):.4f} +/- {np.std(scores):.4f}")

# Create voting classifiers
print("\nTesting Ensemble Strategies:")

# Soft voting (uses probabilities)
print("\n1. Soft Voting (all models with probability):")
voting_soft = VotingClassifier(
    estimators=[('gb', clf1), ('xgb', clf2), ('rf', clf3), ('lgbm', clf4)],
    voting='soft',
    n_jobs=-1
)
scores = cross_val_score(voting_soft, X_scaled, y_bal, cv=cv, scoring='accuracy', n_jobs=-1)
print(f"   CV Score: {np.mean(scores):.4f} +/- {np.std(scores):.4f}")

# Hard voting (majority vote)
print("\n2. Hard Voting (majority vote):")
voting_hard = VotingClassifier(
    estimators=[('gb', clf1), ('xgb', clf2), ('rf', clf3), ('lgbm', clf4)],
    voting='hard',
    n_jobs=-1
)
scores = cross_val_score(voting_hard, X_scaled, y_bal, cv=cv, scoring='accuracy', n_jobs=-1)
print(f"   CV Score: {np.mean(scores):.4f} +/- {np.std(scores):.4f}")

# Test multiple weight configurations
print("\n3. Weighted Soft Voting:")
weights_configs = [
    [2, 2, 1, 1],  # GB and XGB double weight
    [3, 2, 1, 1],  # GB triple weight
    [1, 1, 1, 1],  # Equal
    [2, 1, 2, 1],  # GB and RF double
]

best_score = 0
best_weights = None

for weights in weights_configs:
    voting_weighted = VotingClassifier(
        estimators=[('gb', clf1), ('xgb', clf2), ('rf', clf3), ('lgbm', clf4)],
        voting='soft',
        weights=weights,
        n_jobs=-1
    )
    scores = cross_val_score(voting_weighted, X_scaled, y_bal, cv=cv, scoring='accuracy', n_jobs=-1)
    mean_score = np.mean(scores)
    print(f"   Weights {weights}: {mean_score:.4f} +/- {np.std(scores):.4f}")
    
    if mean_score > best_score:
        best_score = mean_score
        best_weights = weights

# Train best ensemble
print(f"\nBest Ensemble: Weights={best_weights}, CV={best_score:.4f}")

voting_best = VotingClassifier(
    estimators=[('gb', clf1), ('xgb', clf2), ('rf', clf3), ('lgbm', clf4)],
    voting='soft',
    weights=best_weights,
    n_jobs=-1
)

print("\nTraining best ensemble on full data...")
voting_best.fit(X_scaled, y_bal)
y_pred = voting_best.predict(X_test_scaled)

# Save submission
submission = pd.DataFrame({
    'EmployeeID': test_df['EmployeeID'],
    'Attrition': ['Yes' if p == 1 else 'No' for p in y_pred]
})
submission.to_csv('dataset/submission.csv', index=False)

print(f"\nEnsemble submission saved to dataset/submission.csv")

# Also save individual best model predictions for comparison
print("\nTraining individual best model (Gradient Boosting)...")
gb_best = GradientBoostingClassifier(n_estimators=300, learning_rate=0.03, max_depth=8, random_state=42)
gb_best.fit(X_scaled, y_bal)
y_pred_gb = gb_best.predict(X_test_scaled)

gb_submission = pd.DataFrame({
    'EmployeeID': test_df['EmployeeID'],
    'Attrition': ['Yes' if p == 1 else 'No' for p in y_pred_gb]
})
gb_submission.to_csv('submission_ensemble_voting.csv', index=False)
print(f"Voting ensemble saved to submission_ensemble_voting.csv")

print(f"\nDone!")
