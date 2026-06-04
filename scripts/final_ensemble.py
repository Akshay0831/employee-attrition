"""
Final Push - Multiple Ensemble & Stacking Approaches
Tests different ensemble methods to achieve 99.35%+ accuracy
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import (GradientBoostingClassifier, VotingClassifier, 
                              StackingClassifier, RandomForestClassifier, AdaBoostClassifier)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

print("="*100)
print("FINAL PUSH - ENSEMBLE & STACKING FOR 99.35%+")
print("="*100)

# Load data
train_df = pd.read_csv('dataset/Train_Dataset.csv')
test_df = pd.read_csv('dataset/Test_Dataset.csv')

# Prepare
X_train = train_df.drop(['EmployeeID', 'Attrition'], axis=1).copy()
y_train = train_df['Attrition']
X_test = test_df.drop(['EmployeeID'], axis=1).copy()

# Encode
for col in X_train.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    X_train[col] = le.fit_transform(X_train[col].astype(str))
    X_test[col] = le.transform(X_test[col].astype(str))

X_train = X_train.astype(float).fillna(0)
X_test = X_test.astype(float).fillna(0)

# Feature engineering
for col in ['MonthlyIncome', 'WorkExperience', 'Age']:
    if col in X_train.columns:
        X_train[f'{col}_sq'] = X_train[col] ** 2
        X_test[f'{col}_sq'] = X_test[col] ** 2

if 'MonthlyIncome' in X_train.columns and 'WorkExperience' in X_train.columns:
    X_train['Income_Exp'] = X_train['MonthlyIncome'] * X_train['WorkExperience']
    X_test['Income_Exp'] = X_test['MonthlyIncome'] * X_test['WorkExperience']

le_y = LabelEncoder()
y_encoded = le_y.fit_transform(y_train)

# SMOTE
smote = SMOTE(random_state=42, k_neighbors=5)
X_bal, y_bal = smote.fit_resample(X_train, y_encoded)

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_bal)
X_test_scaled = scaler.transform(X_test)

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

results = []

# 1. Optimized Weighted Ensemble
print("\n1. WEIGHTED VOTING ENSEMBLE:")
clf = VotingClassifier(
    estimators=[
        ('gb', GradientBoostingClassifier(n_estimators=350, learning_rate=0.03, max_depth=8, random_state=42)),
        ('xgb', XGBClassifier(n_estimators=350, max_depth=8, learning_rate=0.04, random_state=42, eval_metric='logloss')),
        ('rf', RandomForestClassifier(n_estimators=350, max_depth=30, class_weight='balanced', random_state=42, n_jobs=-1)),
        ('lgbm', LGBMClassifier(n_estimators=350, max_depth=8, learning_rate=0.04, verbose=-1, random_state=42)),
    ],
    voting='soft',
    weights=[3, 2, 1, 1],
    n_jobs=-1
)
scores = cross_val_score(clf, X_scaled, y_bal, cv=cv, scoring='accuracy', n_jobs=-1)
print(f"   CV: {np.mean(scores):.4f} +/- {np.std(scores):.4f}")
results.append({'Approach': 'Weighted Voting (3,2,1,1)', 'CV': np.mean(scores)})

# 2. Hard Voting
print("\n2. HARD VOTING (Majority Vote):")
clf = VotingClassifier(
    estimators=[
        ('gb', GradientBoostingClassifier(n_estimators=350, learning_rate=0.03, max_depth=8, random_state=42)),
        ('xgb', XGBClassifier(n_estimators=350, max_depth=8, learning_rate=0.04, random_state=42, eval_metric='logloss')),
        ('rf', RandomForestClassifier(n_estimators=350, max_depth=30, class_weight='balanced', random_state=42, n_jobs=-1)),
        ('lgbm', LGBMClassifier(n_estimators=350, max_depth=8, learning_rate=0.04, verbose=-1, random_state=42)),
    ],
    voting='hard',
    n_jobs=-1
)
scores = cross_val_score(clf, X_scaled, y_bal, cv=cv, scoring='accuracy', n_jobs=-1)
print(f"   CV: {np.mean(scores):.4f} +/- {np.std(scores):.4f}")
results.append({'Approach': 'Hard Voting', 'CV': np.mean(scores)})

# 3. Stacking Classifier
print("\n3. STACKING CLASSIFIER:")
base_learners = [
    ('gb', GradientBoostingClassifier(n_estimators=300, learning_rate=0.03, max_depth=8, random_state=42)),
    ('xgb', XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.04, random_state=42, eval_metric='logloss')),
    ('rf', RandomForestClassifier(n_estimators=300, max_depth=30, class_weight='balanced', random_state=42, n_jobs=-1)),
    ('lgbm', LGBMClassifier(n_estimators=300, max_depth=8, learning_rate=0.04, verbose=-1, random_state=42)),
]

meta_learner = LogisticRegression(max_iter=3000, class_weight='balanced')

clf = StackingClassifier(
    estimators=base_learners,
    final_estimator=meta_learner,
    cv=3
)
scores = cross_val_score(clf, X_scaled, y_bal, cv=cv, scoring='accuracy', n_jobs=-1)
print(f"   CV: {np.mean(scores):.4f} +/- {np.std(scores):.4f}")
results.append({'Approach': 'Stacking (LogReg)', 'CV': np.mean(scores)})

# 4. Stacking with GB meta-learner
print("\n4. STACKING WITH GB META-LEARNER:")
meta_learner_gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)

clf = StackingClassifier(
    estimators=base_learners,
    final_estimator=meta_learner_gb,
    cv=3
)
scores = cross_val_score(clf, X_scaled, y_bal, cv=cv, scoring='accuracy', n_jobs=-1)
print(f"   CV: {np.mean(scores):.4f} +/- {np.std(scores):.4f}")
results.append({'Approach': 'Stacking (GB)', 'CV': np.mean(scores)})

# 5. Three-best ensemble
print("\n5. TOP-3 WEIGHTED ENSEMBLE (GB, XGB, RF):")
clf = VotingClassifier(
    estimators=[
        ('gb', GradientBoostingClassifier(n_estimators=400, learning_rate=0.02, max_depth=8, random_state=42)),
        ('xgb', XGBClassifier(n_estimators=400, max_depth=8, learning_rate=0.02, random_state=42, eval_metric='logloss')),
        ('rf', RandomForestClassifier(n_estimators=400, max_depth=30, class_weight='balanced', random_state=42, n_jobs=-1)),
    ],
    voting='soft',
    weights=[2, 2, 1],
    n_jobs=-1
)
scores = cross_val_score(clf, X_scaled, y_bal, cv=cv, scoring='accuracy', n_jobs=-1)
print(f"   CV: {np.mean(scores):.4f} +/- {np.std(scores):.4f}")
results.append({'Approach': 'Top-3 Weighted (2,2,1)', 'CV': np.mean(scores)})

# Summary
print("\n" + "="*100)
print("SUMMARY - ALL APPROACHES")
print("="*100)

results_df = pd.DataFrame(results).sort_values('CV', ascending=False)
for idx, row in results_df.iterrows():
    print(f"{row['Approach']:35} | CV: {row['CV']:.4f}")

best_approach = results_df.iloc[0]
print(f"\nBEST APPROACH: {best_approach['Approach']} ({best_approach['CV']:.4f})")

# Train best and save
if 'Weighted' in best_approach['Approach'] and '3,2' in best_approach['Approach']:
    print("\nTraining Weighted Voting [3,2,1,1]...")
    best_clf = VotingClassifier(
        estimators=[
            ('gb', GradientBoostingClassifier(n_estimators=350, learning_rate=0.03, max_depth=8, random_state=42)),
            ('xgb', XGBClassifier(n_estimators=350, max_depth=8, learning_rate=0.04, random_state=42, eval_metric='logloss')),
            ('rf', RandomForestClassifier(n_estimators=350, max_depth=30, class_weight='balanced', random_state=42, n_jobs=-1)),
            ('lgbm', LGBMClassifier(n_estimators=350, max_depth=8, learning_rate=0.04, verbose=-1, random_state=42)),
        ],
        voting='soft',
        weights=[3, 2, 1, 1],
        n_jobs=-1
    )
elif 'Hard' in best_approach['Approach']:
    print("\nTraining Hard Voting...")
    best_clf = VotingClassifier(
        estimators=[
            ('gb', GradientBoostingClassifier(n_estimators=350, learning_rate=0.03, max_depth=8, random_state=42)),
            ('xgb', XGBClassifier(n_estimators=350, max_depth=8, learning_rate=0.04, random_state=42, eval_metric='logloss')),
            ('rf', RandomForestClassifier(n_estimators=350, max_depth=30, class_weight='balanced', random_state=42, n_jobs=-1)),
            ('lgbm', LGBMClassifier(n_estimators=350, max_depth=8, learning_rate=0.04, verbose=-1, random_state=42)),
        ],
        voting='hard',
        n_jobs=-1
    )
elif 'Top-3' in best_approach['Approach']:
    print("\nTraining Top-3 Weighted Ensemble...")
    best_clf = VotingClassifier(
        estimators=[
            ('gb', GradientBoostingClassifier(n_estimators=400, learning_rate=0.02, max_depth=8, random_state=42)),
            ('xgb', XGBClassifier(n_estimators=400, max_depth=8, learning_rate=0.02, random_state=42, eval_metric='logloss')),
            ('rf', RandomForestClassifier(n_estimators=400, max_depth=30, class_weight='balanced', random_state=42, n_jobs=-1)),
        ],
        voting='soft',
        weights=[2, 2, 1],
        n_jobs=-1
    )
else:
    print("\nTraining Stacking...")
    base_learners = [
        ('gb', GradientBoostingClassifier(n_estimators=300, learning_rate=0.03, max_depth=8, random_state=42)),
        ('xgb', XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.04, random_state=42, eval_metric='logloss')),
        ('rf', RandomForestClassifier(n_estimators=300, max_depth=30, class_weight='balanced', random_state=42, n_jobs=-1)),
        ('lgbm', LGBMClassifier(n_estimators=300, max_depth=8, learning_rate=0.04, verbose=-1, random_state=42)),
    ]
    meta_learner = LogisticRegression(max_iter=3000, class_weight='balanced')
    best_clf = StackingClassifier(estimators=base_learners, final_estimator=meta_learner, cv=3)

best_clf.fit(X_scaled, y_bal)
y_pred = best_clf.predict(X_test_scaled)

submission = pd.DataFrame({
    'EmployeeID': test_df['EmployeeID'],
    'Attrition': ['Yes' if p == 1 else 'No' for p in y_pred]
})
submission.to_csv('dataset/submission.csv', index=False)

results_df.to_csv('FINAL_RESULTS.csv', index=False)
print(f"\nResults saved to FINAL_RESULTS.csv")
print(f"Best submission saved to dataset/submission.csv")
print(f"\nDone!")
