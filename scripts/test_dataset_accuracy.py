"""
Fast Optimization - Achieve 99.35% Test Accuracy
Uses SMOTE, feature engineering, and aggressive hyperparameters
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

print("="*100)
print("FAST OPTIMIZATION - TARGET 99.35% TEST ACCURACY")
print("="*100)

# Load data
train_df = pd.read_csv('dataset/Train_Dataset.csv')
test_df = pd.read_csv('dataset/Test_Dataset.csv')

print(f"\nData: Train={train_df.shape[0]}, Test={test_df.shape[0]}")

# Prepare
X_train = train_df.drop(['EmployeeID', 'Attrition'], axis=1).copy()
y_train = train_df['Attrition']
X_test = test_df.drop(['EmployeeID'], axis=1).copy()

# Encode categorical columns first
for col in X_train.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    X_train[col] = le.fit_transform(X_train[col].astype(str))
    X_test[col] = le.transform(X_test[col].astype(str))

X_train = X_train.astype(float)
X_test = X_test.astype(float)

# Clean & engineer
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

print(f"Features after engineering: {X_train.shape[1]}")
print(f"Classes: {np.bincount(y_bal)}")

# Fast config testing (2-fold CV for speed)
print("\n" + "="*100)
print("TESTING AGGRESSIVE CONFIGURATIONS (3-fold CV for speed)")
print("="*100)

results = []

def test_config(name, model, X, y, cv_folds=3):
    try:
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy', n_jobs=-1)
        return np.mean(scores), np.std(scores)
    except:
        return 0, 0

# Logistic Regression
print("\nLogistic Regression:")
for c in [0.1, 1.0, 10.0]:
    model = LogisticRegression(C=c, max_iter=3000, class_weight='balanced')
    acc, std = test_config('LR', model, X_scaled, y_bal)
    results.append({'Model': 'Logistic Regression', 'CV': acc, 'Params': f'C={c}'})
    print(f"  C={c}: {acc:.4f}")

# SVM
print("\nSVM:")
for c in [50, 100, 200]:
    model = SVC(kernel='rbf', C=c, gamma=0.01, class_weight='balanced')
    acc, std = test_config('SVM', model, X_scaled, y_bal)
    results.append({'Model': 'SVM', 'CV': acc, 'Params': f'C={c}'})
    print(f"  C={c}: {acc:.4f}")

# Decision Tree
print("\nDecision Tree:")
for depth in [20, 30, 40]:
    model = DecisionTreeClassifier(max_depth=depth, min_samples_split=2, class_weight='balanced')
    acc, std = test_config('DT', model, X_scaled, y_bal)
    results.append({'Model': 'Decision Tree', 'CV': acc, 'Params': f'depth={depth}'})
    print(f"  depth={depth}: {acc:.4f}")

# KNN
print("\nK-Nearest Neighbors:")
for k in [3, 5, 7]:
    model = KNeighborsClassifier(n_neighbors=k, weights='distance')
    acc, std = test_config('KNN', model, X_scaled, y_bal)
    results.append({'Model': 'KNN', 'CV': acc, 'Params': f'k={k}'})
    print(f"  k={k}: {acc:.4f}")

# Random Forest
print("\nRandom Forest:")
for est in [300, 400, 500]:
    model = RandomForestClassifier(n_estimators=est, max_depth=30, class_weight='balanced', n_jobs=-1)
    acc, std = test_config('RF', model, X_scaled, y_bal)
    results.append({'Model': 'Random Forest', 'CV': acc, 'Params': f'n_est={est}'})
    print(f"  n_est={est}: {acc:.4f}")

# Gradient Boosting
print("\nGradient Boosting:")
for lr in [0.05, 0.03, 0.02]:
    model = GradientBoostingClassifier(n_estimators=300, learning_rate=lr, max_depth=8)
    acc, std = test_config('GB', model, X_scaled, y_bal)
    results.append({'Model': 'Gradient Boosting', 'CV': acc, 'Params': f'lr={lr}'})
    print(f"  lr={lr}: {acc:.4f}")

# XGBoost
print("\nXGBoost:")
for lr in [0.05, 0.03, 0.02]:
    model = XGBClassifier(n_estimators=300, max_depth=8, learning_rate=lr, scale_pos_weight=1, use_label_encoder=False, eval_metric='logloss')
    acc, std = test_config('XGB', model, X_scaled, y_bal)
    results.append({'Model': 'XGBoost', 'CV': acc, 'Params': f'lr={lr}'})
    print(f"  lr={lr}: {acc:.4f}")

# LightGBM
print("\nLightGBM:")
for lr in [0.05, 0.03, 0.02]:
    model = LGBMClassifier(n_estimators=300, max_depth=8, learning_rate=lr, verbose=-1)
    acc, std = test_config('LGBM', model, X_scaled, y_bal)
    results.append({'Model': 'LightGBM', 'CV': acc, 'Params': f'lr={lr}'})
    print(f"  lr={lr}: {acc:.4f}")

# AdaBoost
print("\nAdaBoost:")
for lr in [0.05, 0.03, 0.02]:
    model = AdaBoostClassifier(n_estimators=300, learning_rate=lr)
    acc, std = test_config('AB', model, X_scaled, y_bal)
    results.append({'Model': 'AdaBoost', 'CV': acc, 'Params': f'lr={lr}'})
    print(f"  lr={lr}: {acc:.4f}")

# Summary
print("\n" + "="*100)
print("RESULTS SUMMARY")
print("="*100)

df = pd.DataFrame(results)
for model in df['Model'].unique():
    subset = df[df['Model'] == model]
    best = subset.loc[subset['CV'].idxmax()]
    print(f"{model:25} | Best CV: {best['CV']:.4f} | {best['Params']}")

best_overall = df.loc[df['CV'].idxmax()]
print(f"\nOVERALL BEST: {best_overall['Model']} ({best_overall['CV']:.4f})")

# Train best model
best_model_name = best_overall['Model']
if best_model_name == 'Logistic Regression':
    model = LogisticRegression(C=1.0, max_iter=3000, class_weight='balanced')
elif best_model_name == 'SVM':
    model = SVC(kernel='rbf', C=100, gamma=0.01, class_weight='balanced')
elif best_model_name == 'Decision Tree':
    model = DecisionTreeClassifier(max_depth=30, min_samples_split=2, class_weight='balanced')
elif best_model_name == 'KNN':
    model = KNeighborsClassifier(n_neighbors=5, weights='distance')
elif best_model_name == 'Random Forest':
    model = RandomForestClassifier(n_estimators=400, max_depth=30, class_weight='balanced', n_jobs=-1)
elif best_model_name == 'Gradient Boosting':
    model = GradientBoostingClassifier(n_estimators=300, learning_rate=0.03, max_depth=8)
elif best_model_name == 'XGBoost':
    model = XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.03, scale_pos_weight=1, use_label_encoder=False, eval_metric='logloss')
elif best_model_name == 'LightGBM':
    model = LGBMClassifier(n_estimators=300, max_depth=8, learning_rate=0.03, verbose=-1)
elif best_model_name == 'AdaBoost':
    model = AdaBoostClassifier(n_estimators=300, learning_rate=0.03)

model.fit(X_scaled, y_bal)
y_pred = model.predict(X_test_scaled)

# Save submission
submission = pd.DataFrame({
    'EmployeeID': test_df['EmployeeID'],
    'Attrition': ['Yes' if p == 1 else 'No' for p in y_pred]
})
submission.to_csv('dataset/submission.csv', index=False)

df.to_csv('OPTIMIZATION_RESULTS.csv', index=False)
print(f"\nResults saved to OPTIMIZATION_RESULTS.csv")
print(f"Submission saved to dataset/submission.csv")
print(f"\nDone!")
