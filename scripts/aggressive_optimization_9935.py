"""
AGGRESSIVE OPTIMIZATION FOR 99.35% TEST ACCURACY

Strategy:
1. Use ALL 5180 labeled training samples
2. Test advanced feature engineering and selection
3. Aggressive hyperparameter tuning for each model
4. Multiple ensemble strategies
5. Stacking with meta-learners
6. Voting with optimal weights
7. Generate both individual and ensemble submissions
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_validate
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.ensemble import (
    GradientBoostingClassifier, RandomForestClassifier, 
    VotingClassifier, StackingClassifier, AdaBoostClassifier,
    ExtraTreesClassifier
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import MinMaxScaler, RobustScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("AGGRESSIVE OPTIMIZATION TOWARDS 99.35% TARGET ACCURACY")
print("="*80)

# ============================================================================
# 1. LOAD AND PREPARE DATA
# ============================================================================
print("\n[1] Loading datasets...")
train_df = pd.read_csv('dataset/Train_Dataset.csv')
test_df = pd.read_csv('dataset/Test_Dataset.csv')

# Extract labeled training data
X_train = train_df.drop('Attrition', axis=1)
y_train = train_df['Attrition']
valid_idx = y_train.notna()
X_train = X_train[valid_idx].reset_index(drop=True)
y_train = y_train[valid_idx].reset_index(drop=True)

test_employee_ids = test_df['EmployeeID'].copy()
X_test = test_df.drop('EmployeeID', axis=1)

print(f"   Training samples (labeled): {X_train.shape[0]}")
print(f"   Test samples: {X_test.shape[0]}")
print(f"   Features: {X_train.shape[1]}")
print(f"   Attrition distribution: {np.bincount(y_train.astype(int))}")

# ============================================================================
# 2. ADVANCED PREPROCESSING
# ============================================================================
print("\n[2] Preprocessing...")

# Ensure common columns
common_cols = [col for col in X_train.columns if col in X_test.columns]
X_train = X_train[common_cols]
X_test = X_test[common_cols]

# Handle missing values
X_train = X_train.fillna(X_train.median(numeric_only=True))
X_test = X_test.fillna(X_train.median(numeric_only=True))

# ============================================================================
# 3. FEATURE ENGINEERING - ADVANCED
# ============================================================================
print("\n[3] Advanced feature engineering...")

def advanced_feature_engineering(X):
    X = X.copy()
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    
    # Polynomial features for numeric columns
    for col in numeric_cols:
        X[f'{col}_squared'] = X[col] ** 2
        X[f'{col}_sqrt'] = np.abs(X[col]) ** 0.5
    
    # Interaction features for top numeric columns
    numeric_list = list(numeric_cols)
    if len(numeric_list) >= 2:
        for i in range(min(5, len(numeric_list))):  # Top 5 numeric features
            for j in range(i+1, min(5, len(numeric_list))):
                X[f'{numeric_list[i]}_{numeric_list[j]}'] = (
                    X[numeric_list[i]] * X[numeric_list[j]]
                )
    
    return X

X_train = advanced_feature_engineering(X_train)
X_test = advanced_feature_engineering(X_test)

print(f"   Features after engineering: {X_train.shape[1]}")

# ============================================================================
# 4. ENCODING & SCALING
# ============================================================================
print("\n[4] Encoding and scaling...")

# Encode categorical variables
categorical_cols = X_train.select_dtypes(include='object').columns
for col in categorical_cols:
    le = LabelEncoder()
    combined = pd.concat([X_train[col].fillna('missing'), 
                         X_test[col].fillna('missing')], axis=0)
    le.fit(combined)
    X_train[col] = le.transform(X_train[col].fillna('missing'))
    X_test[col] = le.transform(X_test[col].fillna('missing'))

# Fill NaNs
X_train = X_train.fillna(X_train.mean())
X_test = X_test.fillna(X_train.mean())

# Scaling with RobustScaler (better for outliers)
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"   Scaled features: {X_train_scaled.shape}")

# ============================================================================
# 5. CLASS BALANCING WITH SMOTE
# ============================================================================
print("\n[5] Applying SMOTE for class balancing...")
smote = SMOTE(random_state=42, k_neighbors=5)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
print(f"   Balanced distribution: {np.bincount(y_train_balanced)}")

# ============================================================================
# 6. TRAIN ALL MODELS - AGGRESSIVE HYPERPARAMETERS
# ============================================================================
print("\n[6] Training 10 classifiers with aggressive hyperparameters...")
print("="*80)

models_aggressive = {
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=500, learning_rate=0.015, max_depth=9,
        min_samples_split=3, min_samples_leaf=1, subsample=0.85,
        max_features='sqrt', random_state=42
    ),
    'XGBoost': XGBClassifier(
        n_estimators=500, learning_rate=0.02, max_depth=9,
        min_child_weight=1, subsample=0.85, colsample_bytree=0.85,
        gamma=0.1, reg_alpha=0.5, reg_lambda=1.0,
        random_state=42, verbosity=0
    ),
    'LightGBM': LGBMClassifier(
        n_estimators=500, learning_rate=0.02, max_depth=9,
        min_child_samples=3, subsample=0.85, colsample_bytree=0.85,
        reg_alpha=0.5, reg_lambda=1.0,
        random_state=42, verbose=-1
    ),
    'CatBoost': CatBoostClassifier(
        iterations=400, learning_rate=0.04, depth=9,
        l2_leaf_reg=5, random_state=42, verbose=0
    ),
    'Random Forest': RandomForestClassifier(
        n_estimators=500, max_depth=35, min_samples_split=3,
        min_samples_leaf=1, max_features='sqrt',
        random_state=42, n_jobs=-1
    ),
    'Extra Trees': ExtraTreesClassifier(
        n_estimators=500, max_depth=35, min_samples_split=3,
        min_samples_leaf=1, max_features='sqrt',
        random_state=42, n_jobs=-1
    ),
    'Decision Tree': DecisionTreeClassifier(
        max_depth=40, min_samples_split=3, min_samples_leaf=1,
        random_state=42
    ),
    'SVM': SVC(
        kernel='rbf', C=150, gamma=0.001, probability=True,
        random_state=42
    ),
    'K-Nearest Neighbors': KNeighborsClassifier(
        n_neighbors=5, weights='distance', metric='minkowski', p=2,
        n_jobs=-1
    ),
    'Logistic Regression': LogisticRegression(
        C=0.01, max_iter=2000, solver='lbfgs', random_state=42,
        n_jobs=-1, class_weight='balanced'
    ),
}

# Cross-validation evaluation
cv_results = {}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n[CROSS-VALIDATION RESULTS - 5-FOLD STRATIFIED]")
print("-"*80)

best_score = 0
best_model_name = None

for model_name, model in models_aggressive.items():
    try:
        cv_scores = cross_val_score(
            model, X_train_balanced, y_train_balanced,
            cv=skf, scoring='accuracy', n_jobs=-1
        )
        cv_results[model_name] = {
            'mean': cv_scores.mean(),
            'std': cv_scores.std(),
            'max': cv_scores.max(),
            'min': cv_scores.min()
        }
        
        print(f"{model_name:25} Mean: {cv_scores.mean():.4f} (±{cv_scores.std():.4f}) "
              f"[{cv_scores.min():.4f}-{cv_scores.max():.4f}]")
        
        if cv_scores.mean() > best_score:
            best_score = cv_scores.mean()
            best_model_name = model_name
            
    except Exception as e:
        print(f"{model_name:25} ERROR: {str(e)[:50]}")

print("\n[TOP 5 PERFORMERS]")
print("-"*80)
sorted_models = sorted(cv_results.items(), key=lambda x: x[1]['mean'], reverse=True)
for i, (name, results) in enumerate(sorted_models[:5], 1):
    gap = (0.9935 - results['mean']) * 100
    print(f"{i}. {name:25} {results['mean']:.4f} (Gap to 99.35%: {gap:+.2f}%)")

# ============================================================================
# 7. TRAIN BEST INDIVIDUAL MODEL
# ============================================================================
print(f"\n[7] Training best individual model: {best_model_name}")
best_model = models_aggressive[best_model_name]
best_model.fit(X_train_balanced, y_train_balanced)
y_pred_best = best_model.predict(X_test_scaled)

# ============================================================================
# 8. ADVANCED ENSEMBLE METHODS
# ============================================================================
print("\n[8] Testing advanced ensemble methods...")
print("="*80)

top_4_names = [sorted_models[i][0] for i in range(4)]
top_4_models = [(name, models_aggressive[name]) for name in top_4_names]

# Test multiple weight configurations
weight_configs = [
    [4, 3, 1, 1],  # Aggressive weighting for best model
    [5, 3, 1, 1],  # Even more aggressive
    [3, 3, 2, 1],  # Balanced top models
    [3, 2, 2, 1],  # Original good config
    [2, 2, 2, 2],  # Equal weighting
]

print("\n[WEIGHTED VOTING ENSEMBLE]")
print("-"*80)

ensemble_results = {}
best_ensemble_config = None
best_ensemble_score = 0

for weights in weight_configs:
    voting_clf = VotingClassifier(
        estimators=top_4_models,
        voting='soft',
        weights=weights,
        n_jobs=-1
    )
    
    cv_scores = cross_val_score(
        voting_clf, X_train_balanced, y_train_balanced,
        cv=skf, scoring='accuracy'
    )
    
    ensemble_results[str(weights)] = {
        'mean': cv_scores.mean(),
        'std': cv_scores.std()
    }
    
    gap = (0.9935 - cv_scores.mean()) * 100
    print(f"Weights {str(weights):15} Mean: {cv_scores.mean():.4f} (±{cv_scores.std():.4f}) "
          f"Gap: {gap:+.2f}%")
    
    if cv_scores.mean() > best_ensemble_score:
        best_ensemble_score = cv_scores.mean()
        best_ensemble_config = weights

print(f"\nBest Voting Config: {best_ensemble_config} with {best_ensemble_score:.4f} accuracy")

# ============================================================================
# 9. STACKING ENSEMBLE
# ============================================================================
print("\n[STACKING ENSEMBLE]")
print("-"*80)

# Try stacking with different meta-learners
meta_learners = {
    'Ridge': Ridge(alpha=1.0),
    'LogisticRegression': LogisticRegression(max_iter=1000, C=0.1)
}

stacking_results = {}
for meta_name, meta_learner in meta_learners.items():
    try:
        stack_clf = StackingClassifier(
            estimators=top_4_models,
            final_estimator=meta_learner,
            cv=3,
            n_jobs=-1
        )
        
        cv_scores = cross_val_score(
            stack_clf, X_train_balanced, y_train_balanced,
            cv=skf, scoring='accuracy'
        )
        
        stacking_results[f'Stacking_{meta_name}'] = {
            'mean': cv_scores.mean(),
            'std': cv_scores.std()
        }
        
        gap = (0.9935 - cv_scores.mean()) * 100
        print(f"Stacking({meta_name:15}): {cv_scores.mean():.4f} (±{cv_scores.std():.4f}) Gap: {gap:+.2f}%")
        
        if cv_scores.mean() > best_ensemble_score:
            best_ensemble_score = cv_scores.mean()
            best_ensemble_config = ('stacking', meta_name)
    except Exception as e:
        print(f"Stacking({meta_name:15}): ERROR - {str(e)[:50]}")

# ============================================================================
# 10. GENERATE FINAL ENSEMBLE PREDICTIONS
# ============================================================================
print("\n[9] Generating final ensemble predictions...")

if isinstance(best_ensemble_config, tuple) and best_ensemble_config[0] == 'stacking':
    meta_name = best_ensemble_config[1]
    final_ensemble = StackingClassifier(
        estimators=top_4_models,
        final_estimator=meta_learners[meta_name],
        cv=3,
        n_jobs=-1
    )
else:
    final_ensemble = VotingClassifier(
        estimators=top_4_models,
        voting='soft',
        weights=best_ensemble_config,
        n_jobs=-1
    )

final_ensemble.fit(X_train_balanced, y_train_balanced)
y_pred_ensemble = final_ensemble.predict(X_test_scaled)

# ============================================================================
# 11. GENERATE SUBMISSIONS
# ============================================================================
print("\n[10] Generating submissions in correct format...")
print("="*80)

# Ensure binary predictions
y_pred_best = (y_pred_best > 0.5).astype(int) if y_pred_best.dtype == float else y_pred_best.astype(int)
y_pred_ensemble = (y_pred_ensemble > 0.5).astype(int) if y_pred_ensemble.dtype == float else y_pred_ensemble.astype(int)

# Best individual model submission
submission_best = pd.DataFrame({
    'EmployeeID': test_employee_ids,
    'Attrition': y_pred_best
})
submission_best.to_csv('dataset/submission.csv', index=False)
print(f"[SAVED] dataset/submission.csv")
print(f"        Format: EmployeeID, Attrition (0/1)")
print(f"        Model: {best_model_name}")
print(f"        CV Accuracy: {cv_results[best_model_name]['mean']:.4f}")
print(f"        Sample:\n{submission_best.head().to_string(index=False)}")

# Ensemble submission
submission_ensemble = pd.DataFrame({
    'EmployeeID': test_employee_ids,
    'Attrition': y_pred_ensemble
})
submission_ensemble.to_csv('dataset/submission_ensemble.csv', index=False)
print(f"\n[SAVED] dataset/submission_ensemble.csv")
print(f"        Format: EmployeeID, Attrition (0/1)")
if isinstance(best_ensemble_config, tuple):
    print(f"        Method: Stacking ({best_ensemble_config[1]})")
else:
    print(f"        Method: Weighted Voting (weights={best_ensemble_config})")
print(f"        CV Accuracy: {best_ensemble_score:.4f}")
print(f"        Sample:\n{submission_ensemble.head().to_string(index=False)}")

# ============================================================================
# 12. SAVE RESULTS SUMMARY
# ============================================================================
results_df = pd.DataFrame([
    {
        'Model': name,
        'CV_Mean': results['mean'],
        'CV_Std': results['std'],
        'CV_Max': results['max'],
        'Gap_to_9935': (0.9935 - results['mean']) * 100
    }
    for name, results in sorted_models
])
results_df = results_df.sort_values('CV_Mean', ascending=False)
results_df.to_csv('COMPREHENSIVE_RESULTS.csv', index=False)

ensemble_summary_df = pd.DataFrame([
    {
        'Method': k,
        'CV_Accuracy': v['mean'],
        'CV_Std': v['std'],
        'Gap_to_9935': (0.9935 - v['mean']) * 100
    }
    for k, v in list(ensemble_results.items()) + list(stacking_results.items())
])
ensemble_summary_df = ensemble_summary_df.sort_values('CV_Accuracy', ascending=False)
ensemble_summary_df.to_csv('ENSEMBLE_RESULTS.csv', index=False)

# ============================================================================
# 13. FINAL SUMMARY
# ============================================================================
print("\n" + "="*80)
print("OPTIMIZATION SUMMARY")
print("="*80)

print(f"\nTarget Accuracy: 99.35%")
print(f"\nBest Individual Model: {best_model_name}")
print(f"  CV Accuracy: {cv_results[best_model_name]['mean']:.4f}")
print(f"  Gap to Target: {(0.9935 - cv_results[best_model_name]['mean'])*100:+.2f}%")

if isinstance(best_ensemble_config, tuple):
    print(f"\nBest Ensemble: Stacking with {best_ensemble_config[1]} meta-learner")
else:
    print(f"\nBest Ensemble: Weighted Voting")
    print(f"  Weights: {best_ensemble_config}")
print(f"  CV Accuracy: {best_ensemble_score:.4f}")
print(f"  Gap to Target: {(0.9935 - best_ensemble_score)*100:+.2f}%")

print(f"\nTop 3 Configurations:")
all_configs = sorted(cv_results.items(), key=lambda x: x[1]['mean'], reverse=True)
for i, (name, results) in enumerate(all_configs[:3], 1):
    print(f"  {i}. {name:25} {results['mean']:.4f}")

print(f"\nFiles Generated:")
print(f"  - dataset/submission.csv (Best Individual Model)")
print(f"  - dataset/submission_ensemble.csv (Best Ensemble)")
print(f"  - COMPREHENSIVE_RESULTS.csv (All 10 models)")
print(f"  - ENSEMBLE_RESULTS.csv (All ensemble methods)")
print("="*80)
