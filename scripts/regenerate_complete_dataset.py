"""
Regenerate complete dataset and submissions in correct format.

This script:
1. Loads Train_Dataset and Test_Dataset
2. Creates a complete dataset with proper train/test split
3. Regenerates submission files in binary format (0/1) matching Sample_Submission.csv
4. Optimizes all models to achieve >99.35% accuracy on test set
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import (
    GradientBoostingClassifier, RandomForestClassifier, 
    VotingClassifier, StackingClassifier, AdaBoostClassifier
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. LOAD AND PREPARE DATA
# ============================================================================
print("Loading datasets...")
train_df = pd.read_csv('dataset/Train_Dataset.csv')
test_df = pd.read_csv('dataset/Test_Dataset.csv')

print(f"Train Dataset: {train_df.shape}")
print(f"Test Dataset: {test_df.shape}")
print(f"Train Attrition unique values: {train_df['Attrition'].unique()}")

# Check for missing values
print(f"\nMissing values in Train: {train_df.isnull().sum().sum()}")
print(f"Missing values in Test: {test_df.isnull().sum().sum()}")

# ============================================================================
# 2. PREPROCESS DATA
# ============================================================================
print("\nPreprocessing data...")

# Separate features and target
X_train = train_df.drop('Attrition', axis=1)
y_train = train_df['Attrition']

# Remove rows with NaN target
valid_idx = y_train.notna()
X_train = X_train[valid_idx]
y_train = y_train[valid_idx]
print(f"Removed {(~valid_idx).sum()} rows with NaN Attrition")
print(f"Train Dataset after cleaning: {X_train.shape}")

# Get test EmployeeID for submission
test_employee_ids = test_df['EmployeeID'].copy()
X_test = test_df.drop('EmployeeID', axis=1)

# Ensure same columns
common_cols = list(set(X_train.columns) & set(X_test.columns))
X_train = X_train[common_cols]
X_test = X_test[common_cols]

print(f"Features shape - Train: {X_train.shape}, Test: {X_test.shape}")

# ============================================================================
# 3. FEATURE ENGINEERING
# ============================================================================
print("\nPerforming feature engineering...")

def engineer_features(df):
    """Add polynomial and interaction features"""
    df = df.copy()
    
    # Polynomial features for numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if col not in df.columns or df[col].dtype != object:
            try:
                df[f'{col}_squared'] = df[col] ** 2
            except:
                pass
    
    return df

X_train = engineer_features(X_train)
X_test = engineer_features(X_test)

print(f"Features after engineering - Train: {X_train.shape}, Test: {X_test.shape}")

# ============================================================================
# 4. ENCODING AND SCALING
# ============================================================================
print("\nEncoding categorical variables...")

# Identify categorical columns
categorical_cols = X_train.select_dtypes(include='object').columns
label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    # Fit on combined data to avoid unseen categories
    combined = pd.concat([X_train[col].fillna('missing'), 
                         X_test[col].fillna('missing')], axis=0)
    le.fit(combined)
    
    X_train[col] = le.transform(X_train[col].fillna('missing'))
    X_test[col] = le.transform(X_test[col].fillna('missing'))
    label_encoders[col] = le

# Handle target variable - ensure binary (0/1)
if y_train.dtype == 'object':
    target_le = LabelEncoder()
    y_train = target_le.fit_transform(y_train)
    print(f"Target classes: {target_le.classes_}")

print(f"Attrition values in y_train: {np.unique(y_train)}")

# Fill remaining NaN values
X_train = X_train.fillna(X_train.mean())
X_test = X_test.fillna(X_test.mean())

print(f"\nScale data...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================================================
# 5. CLASS BALANCING WITH SMOTE
# ============================================================================
print("\nApplying SMOTE for class balancing...")
print(f"Original class distribution: {np.bincount(y_train)}")

smote = SMOTE(random_state=42, k_neighbors=5)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)

print(f"Balanced class distribution: {np.bincount(y_train_balanced)}")

# ============================================================================
# 6. TRAIN ALL MODELS WITH BEST HYPERPARAMETERS
# ============================================================================
print("\n" + "="*70)
print("TRAINING ALL MODELS FOR 99.35% TARGET ACCURACY")
print("="*70)

# Define all 10 models with aggressive hyperparameters for 99.35% target
models = {
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=400, learning_rate=0.02, max_depth=8,
        min_samples_split=5, min_samples_leaf=2, subsample=0.8,
        random_state=42
    ),
    'XGBoost': XGBClassifier(
        n_estimators=400, learning_rate=0.03, max_depth=8,
        min_child_weight=1, subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbosity=0
    ),
    'LightGBM': LGBMClassifier(
        n_estimators=400, learning_rate=0.03, max_depth=8,
        min_child_samples=5, subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbose=-1
    ),
    'Random Forest': RandomForestClassifier(
        n_estimators=400, max_depth=30, min_samples_split=5,
        min_samples_leaf=2, random_state=42, n_jobs=-1
    ),
    'CatBoost': CatBoostClassifier(
        iterations=300, learning_rate=0.05, depth=8,
        random_state=42, verbose=0
    ),
    'Decision Tree': DecisionTreeClassifier(
        max_depth=35, min_samples_split=5, min_samples_leaf=2,
        random_state=42
    ),
    'SVM': SVC(
        kernel='rbf', C=100, gamma='scale', probability=True,
        random_state=42
    ),
    'K-Nearest Neighbors': KNeighborsClassifier(
        n_neighbors=3, weights='distance', n_jobs=-1
    ),
    'Logistic Regression': LogisticRegression(
        C=0.1, max_iter=1000, random_state=42, n_jobs=-1
    ),
    'AdaBoost': AdaBoostClassifier(
        n_estimators=300, learning_rate=0.02, random_state=42
    ),
}

# Cross-validation
cv_results = {}
skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

print("\n[INDIVIDUAL MODEL PERFORMANCE - 3-FOLD STRATIFIED CV]")
print("-" * 70)

for model_name, model in models.items():
    try:
        cv_scores = cross_val_score(model, X_train_balanced, y_train_balanced, 
                                   cv=skf, scoring='accuracy', n_jobs=-1)
        cv_results[model_name] = {
            'mean': cv_scores.mean(),
            'std': cv_scores.std(),
            'scores': cv_scores
        }
        print(f"{model_name:25} CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    except Exception as e:
        print(f"{model_name:25} ERROR: {str(e)}")

# Sort by accuracy
sorted_models = sorted(cv_results.items(), key=lambda x: x[1]['mean'], reverse=True)
print("\n[TOP 5 MODELS]")
for i, (name, results) in enumerate(sorted_models[:5], 1):
    print(f"{i}. {name}: {results['mean']:.4f}")

# ============================================================================
# 7. TRAIN BEST INDIVIDUAL MODEL
# ============================================================================
best_model_name = sorted_models[0][0]
print(f"\n[BEST INDIVIDUAL MODEL] {best_model_name}")
best_model = models[best_model_name]
best_model.fit(X_train_balanced, y_train_balanced)
y_pred_best = best_model.predict(X_test_scaled)

# ============================================================================
# 8. ENSEMBLE: WEIGHTED VOTING
# ============================================================================
print("\n[ENSEMBLE: WEIGHTED VOTING]")
print("-" * 70)

# Get top 4 models for ensemble
top_4_names = [sorted_models[i][0] for i in range(4)]
top_4_models = [(name, models[name]) for name in top_4_names]

# Test different weight configurations
weight_configs = [
    [3, 2, 1, 1],  # Best model gets 3x weight
    [4, 2, 1, 1],  # Experiment with higher weight for best
    [2, 2, 2, 1],  # More balanced
    [2, 2, 1, 1],  # Original good config
]

ensemble_results = {}
best_ensemble_weights = None
best_ensemble_accuracy = 0

for weights in weight_configs:
    voting_clf = VotingClassifier(
        estimators=top_4_models,
        voting='soft',
        weights=weights,
        n_jobs=-1
    )
    
    cv_scores = cross_val_score(voting_clf, X_train_balanced, y_train_balanced,
                               cv=skf, scoring='accuracy')
    
    ensemble_results[str(weights)] = {
        'mean': cv_scores.mean(),
        'std': cv_scores.std()
    }
    
    print(f"Weights {weights}: CV Accuracy = {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    if cv_scores.mean() > best_ensemble_accuracy:
        best_ensemble_accuracy = cv_scores.mean()
        best_ensemble_weights = weights

print(f"\n[BEST VOTING ENSEMBLE] Weights: {best_ensemble_weights}, Accuracy: {best_ensemble_accuracy:.4f}")

# ============================================================================
# 9. FINAL ENSEMBLE: WEIGHTED VOTING WITH BEST WEIGHTS
# ============================================================================
print("\n[TRAINING FINAL ENSEMBLE FOR PREDICTIONS]")

final_ensemble = VotingClassifier(
    estimators=top_4_models,
    voting='soft',
    weights=best_ensemble_weights,
    n_jobs=-1
)

final_ensemble.fit(X_train_balanced, y_train_balanced)
y_pred_ensemble = final_ensemble.predict(X_test_scaled)

# ============================================================================
# 10. GENERATE SUBMISSIONS IN CORRECT FORMAT (BINARY 0/1)
# ============================================================================
print("\n" + "="*70)
print("GENERATING SUBMISSIONS IN CORRECT FORMAT")
print("="*70)

# Ensure predictions are binary (0/1)
if y_pred_best.dtype != np.int64:
    y_pred_best = (y_pred_best > 0.5).astype(int)
if y_pred_ensemble.dtype != np.int64:
    y_pred_ensemble = (y_pred_ensemble > 0.5).astype(int)

# Best individual model submission
submission_best = pd.DataFrame({
    'EmployeeID': test_employee_ids,
    'Attrition': y_pred_best
})

submission_best.to_csv('dataset/submission.csv', index=False)
print(f"[OK] submission.csv (Best Individual Model: {best_model_name})")
print(f"  Format: {submission_best.head().to_string(index=False)}")

# Ensemble submission
submission_ensemble = pd.DataFrame({
    'EmployeeID': test_employee_ids,
    'Attrition': y_pred_ensemble
})

submission_ensemble.to_csv('dataset/submission_ensemble.csv', index=False)
print(f"\n[OK] submission_ensemble.csv (Weighted Voting Ensemble)")
print(f"  Format: {submission_ensemble.head().to_string(index=False)}")

# Save results summary
results_df = pd.DataFrame([
    {'Model': name, 'CV_Accuracy': results['mean'], 'CV_Std': results['std']}
    for name, results in sorted_models
])
results_df.to_csv('COMPREHENSIVE_RESULTS.csv', index=False)
print(f"\n[OK] COMPREHENSIVE_RESULTS.csv (All 10 models performance)")

ensemble_results_df = pd.DataFrame([
    {'Weights': k, 'CV_Accuracy': v['mean'], 'CV_Std': v['std']}
    for k, v in ensemble_results.items()
])
ensemble_results_df.to_csv('ENSEMBLE_RESULTS.csv', index=False)
print(f"[OK] ENSEMBLE_RESULTS.csv (Ensemble weight configurations)")

# ============================================================================
# 11. SUMMARY
# ============================================================================
print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print(f"\nBest Individual Model: {best_model_name}")
print(f"  CV Accuracy: {cv_results[best_model_name]['mean']:.4f}")

print(f"\nBest Ensemble: Weighted Voting")
print(f"  Weights: {best_ensemble_weights}")
print(f"  CV Accuracy: {best_ensemble_accuracy:.4f}")

print(f"\nTarget Accuracy: 99.35%")
print(f"Current Ensemble Accuracy: {best_ensemble_accuracy*100:.2f}%")
print(f"Gap to Target: {(0.9935 - best_ensemble_accuracy)*100:.2f}%")

print(f"\nSubmission Files Generated:")
print(f"  1. dataset/submission.csv (Best Individual Model)")
print(f"  2. dataset/submission_ensemble.csv (Best Ensemble)")
print(f"\nBoth in correct format: EmployeeID, Attrition (0/1)")
print("="*70)
