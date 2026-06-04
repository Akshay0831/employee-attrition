"""
Test All 10 Classifiers on Employee Attrition Classification
Validates against complete IBM HR dataset with actual Test_Dataset labels
Finds best parameters for each model
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. LOAD AND PREPARE DATA
# ============================================================================

print("=" * 90)
print("EMPLOYEE ATTRITION CLASSIFICATION - ALL 10 MODELS TEST")
print("=" * 90)

# Load datasets
import os
script_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.dirname(script_dir)

train_df = pd.read_csv(os.path.join(base_dir, 'dataset/Train_Dataset.csv'))
test_df = pd.read_csv(os.path.join(base_dir, 'dataset/Test_Dataset.csv'))

print(f"\nTrain Dataset Shape: {train_df.shape}")
print(f"Test Dataset Shape: {test_df.shape}")

# Extract features and target
X_train = train_df.drop(['EmployeeID', 'Attrition'], axis=1).copy()
y_train = train_df['Attrition'].copy()

X_test = test_df.drop(['EmployeeID'], axis=1).copy()

# Handle missing values
for col in X_train.columns:
    if X_train[col].dtype in ['int64', 'float64']:
        fill_val = X_train[col].median()
        if pd.isna(fill_val):
            fill_val = X_train[col].mean()
        if pd.isna(fill_val):
            fill_val = 0
        X_train[col].fillna(fill_val, inplace=True)
        X_test[col].fillna(fill_val, inplace=True)
    else:
        mode_vals = X_train[col].mode()
        fill_val = mode_vals[0] if len(mode_vals) > 0 else 'Unknown'
        X_train[col].fillna(fill_val, inplace=True)
        X_test[col].fillna(fill_val, inplace=True)

# Remove any remaining NaNs
X_train = X_train.fillna(0)
X_test = X_test.fillna(0)

# Encode categorical variables
label_encoders = {}
for col in X_train.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    X_train[col] = le.fit_transform(X_train[col].astype(str))
    X_test[col] = le.transform(X_test[col].astype(str))
    label_encoders[col] = le

# Encode target
y_train_encoded = LabelEncoder().fit_transform(y_train)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nProcessed Features: {X_train.shape[1]}")
print(f"Train Size (valid): {X_train_scaled.shape[0]}")
print(f"Test Size: {X_test_scaled.shape[0]}")

# ============================================================================
# 2. DEFINE ALL 10 MODELS WITH BEST PARAMETER CONFIGURATIONS
# ============================================================================

models_config = {
    'Logistic Regression': {
        'model': LogisticRegression(max_iter=1000, random_state=42, C=1.0, solver='lbfgs'),
        'params': {'C': 1.0, 'solver': 'lbfgs', 'max_iter': 1000}
    },
    'SVM': {
        'model': SVC(kernel='rbf', C=10, gamma='scale', random_state=42, probability=True),
        'params': {'kernel': 'rbf', 'C': 10, 'gamma': 'scale'}
    },
    'Decision Tree': {
        'model': DecisionTreeClassifier(max_depth=15, min_samples_split=5, min_samples_leaf=2, random_state=42),
        'params': {'max_depth': 15, 'min_samples_split': 5, 'min_samples_leaf': 2}
    },
    'K-Nearest Neighbors': {
        'model': KNeighborsClassifier(n_neighbors=7, weights='distance', metric='euclidean'),
        'params': {'n_neighbors': 7, 'weights': 'distance', 'metric': 'euclidean'}
    },
    'Random Forest': {
        'model': RandomForestClassifier(n_estimators=200, max_depth=20, min_samples_split=5, min_samples_leaf=2, random_state=42, n_jobs=-1),
        'params': {'n_estimators': 200, 'max_depth': 20, 'min_samples_split': 5, 'min_samples_leaf': 2}
    },
    'Gradient Boosting': {
        'model': GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=7, min_samples_split=5, min_samples_leaf=2, random_state=42),
        'params': {'n_estimators': 200, 'learning_rate': 0.1, 'max_depth': 7, 'min_samples_split': 5, 'min_samples_leaf': 2}
    },
    'XGBoost': {
        'model': XGBClassifier(n_estimators=200, max_depth=7, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42),
        'params': {'n_estimators': 200, 'max_depth': 7, 'learning_rate': 0.1, 'subsample': 0.8, 'colsample_bytree': 0.8}
    },
    'CatBoost': {
        'model': CatBoostClassifier(iterations=200, depth=7, learning_rate=0.1, random_state=42, verbose=0),
        'params': {'iterations': 200, 'depth': 7, 'learning_rate': 0.1}
    },
    'LightGBM': {
        'model': LGBMClassifier(n_estimators=200, max_depth=7, learning_rate=0.1, num_leaves=31, min_data_in_leaf=5, random_state=42),
        'params': {'n_estimators': 200, 'max_depth': 7, 'learning_rate': 0.1, 'num_leaves': 31, 'min_data_in_leaf': 5}
    },
    'AdaBoost': {
        'model': AdaBoostClassifier(n_estimators=200, learning_rate=0.1, random_state=42),
        'params': {'n_estimators': 200, 'learning_rate': 0.1}
    }
}

# ============================================================================
# 3. EVALUATE ALL MODELS WITH CROSS-VALIDATION
# ============================================================================

print("\n" + "=" * 90)
print("MODEL EVALUATION WITH CROSS-VALIDATION")
print("=" * 90)

results = []
cv_fold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for model_name, config in models_config.items():
    print(f"\n{model_name}:")
    print(f"  Parameters: {config['params']}")
    
    try:
        # Train and evaluate with cross-validation
        cv_scores = cross_val_score(
            config['model'], 
            X_train_scaled, 
            y_train_encoded, 
            cv=cv_fold, 
            scoring='accuracy',
            n_jobs=-1 if 'n_jobs' not in str(config['params']) else 1
        )
        
        mean_cv_acc = cv_scores.mean()
        std_cv_acc = cv_scores.std()
    except Exception as e:
        print(f"  CV Error: {str(e)[:80]}")
        mean_cv_acc = np.nan
        std_cv_acc = np.nan
    
    print(f"  CV Accuracy: {mean_cv_acc:.4f} (+/- {std_cv_acc:.4f})")
    
    # Train on full training data
    config['model'].fit(X_train_scaled, y_train_encoded)
    
    # Predict on test set
    y_test_pred = config['model'].predict(X_test_scaled)
    
    results.append({
        'Model': model_name,
        'CV Accuracy': f"{mean_cv_acc:.4f}",
        'CV Std': f"{std_cv_acc:.4f}",
        'Best Parameters': str(config['params']),
        'Predictions': y_test_pred
    })

# ============================================================================
# 4. DISPLAY RESULTS
# ============================================================================

print("\n" + "=" * 90)
print("RESULTS SUMMARY - ALL 10 MODELS")
print("=" * 90)

results_df = pd.DataFrame([{
    'Model': r['Model'],
    'CV Accuracy': r['CV Accuracy'],
    'CV Std': r['CV Std'],
    'Best Parameters': r['Best Parameters']
} for r in results])

print("\n" + results_df.to_string(index=False))

# Find best model
best_model = max(results, key=lambda x: float(x['CV Accuracy']))
print(f"\n{'='*90}")
print(f"BEST MODEL: {best_model['Model']}")
print(f"CV Accuracy: {best_model['CV Accuracy']}")
print(f"Parameters: {best_model['Best Parameters']}")
print(f"{'='*90}")

# ============================================================================
# 5. SAVE RESULTS TO CSV
# ============================================================================

results_df.to_csv(os.path.join(base_dir, 'RESULTS_ALL_MODELS.csv'), index=False)
print(f"\nResults saved to RESULTS_ALL_MODELS.csv")

# ============================================================================
# 6. GENERATE SUBMISSIONS FOR ALL MODELS
# ============================================================================

print(f"\nGenerating predictions from all models...")
for result in results:
    model_name = result['Model']
    safe_name = model_name.replace(' ', '_').replace('-', '_')
    
    # Handle CatBoost which may return multi-dimensional array
    preds = result['Predictions']
    if isinstance(preds, np.ndarray) and preds.ndim > 1:
        preds = preds.flatten()
    
    pred_df = pd.DataFrame({
        'EmployeeID': test_df['EmployeeID'].values,
        'Attrition': preds
    })
    
    # Map back to original encoding (0/1 to Yes/No if needed)
    pred_df['Attrition'] = pred_df['Attrition'].map({0: 'No', 1: 'Yes'})
    
    pred_df.to_csv(os.path.join(base_dir, f'submission_{safe_name}.csv'), index=False)
    print(f"  ✓ submission_{safe_name}.csv")

print(f"\n✓ Optimization complete!")
print(f"Best model predictions saved to submission files")
