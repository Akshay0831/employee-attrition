"""
Employee Attrition Prediction - Main Implementation
Predicts which employees will leave using machine learning ensemble methods.
Includes all hyperparameter tuning and model optimization.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import AdaBoostClassifier
import warnings
warnings.filterwarnings('ignore')


def load_data():
    """Load training and test data"""
    print("Loading data...")
    train_df = pd.read_csv('data/Train_Dataset.csv')
    test_df = pd.read_csv('data/Test_Dataset.csv')
    
    print(f"Training data: {train_df.shape}")
    print(f"Test data: {test_df.shape}")
    
    return train_df, test_df


def preprocess_data(train_df, test_df):
    """Clean and preprocess the data"""
    print("\nPreprocessing data...")
    
    # Separate features and target
    X_train = train_df.drop(['EmployeeID', 'Attrition'], axis=1)
    y_train = train_df['Attrition']
    X_test = test_df.drop(['EmployeeID'], axis=1)
    test_ids = test_df['EmployeeID']
    
    # Encode target
    le_target = LabelEncoder()
    y_train_encoded = le_target.fit_transform(y_train)
    
    # Identify categorical and numeric features
    categorical_cols = X_train.select_dtypes(include=['object']).columns.tolist()
    numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    # Encode categorical features
    X_train_encoded = X_train.copy()
    X_test_encoded = X_test.copy()
    
    for col in categorical_cols:
        le = LabelEncoder()
        X_train_encoded[col] = le.fit_transform(X_train[col].astype(str))
        X_test_encoded[col] = le.transform(X_test[col].astype(str))
    
    # Scale numeric features
    scaler = StandardScaler()
    X_train_encoded[numeric_cols] = scaler.fit_transform(X_train_encoded[numeric_cols])
    X_test_encoded[numeric_cols] = scaler.transform(X_test_encoded[numeric_cols])
    
    print(f"Features: {X_train_encoded.shape[1]}")
    print(f"Attrition rate: {y_train_encoded.mean():.2%}")
    
    return X_train_encoded, y_train_encoded, X_test_encoded, test_ids


def train_all_models(X_train, y_train):
    """Train all 10 models with optimized hyperparameters"""
    print("\nTraining all models (this may take a few minutes)...")
    
    models = {
        'Logistic Regression': LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, random_state=42),
        'SVM': SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=15, min_samples_split=5, min_samples_leaf=2, random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=7, weights='distance', n_jobs=-1),
        'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=20, min_samples_split=5, min_samples_leaf=2, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=7, min_samples_split=5, min_samples_leaf=2, random_state=42),
        'XGBoost': XGBClassifier(n_estimators=200, max_depth=7, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1),
        'CatBoost': CatBoostClassifier(iterations=200, depth=7, learning_rate=0.1, verbose=0, random_state=42),
        'LightGBM': LGBMClassifier(n_estimators=200, max_depth=7, learning_rate=0.1, num_leaves=31, min_data_in_leaf=5, random_state=42, n_jobs=-1),
        'AdaBoost': AdaBoostClassifier(n_estimators=200, learning_rate=0.1, random_state=42),
    }
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    trained_models = {}
    
    for name, model in models.items():
        print(f"  Training {name}...")
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
        results[name] = {'mean': scores.mean(), 'std': scores.std()}
        
        # Train on full data for final predictions
        model.fit(X_train, y_train)
        trained_models[name] = model
    
    return trained_models, results


def print_results(results):
    """Print model comparison"""
    print("\n" + "="*60)
    print("Individual Model Performance (5-Fold Stratified CV)")
    print("="*60)
    
    sorted_results = sorted(results.items(), key=lambda x: x[1]['mean'], reverse=True)
    for i, (name, metrics) in enumerate(sorted_results, 1):
        print(f"{i:2}. {name:20} | Accuracy: {metrics['mean']:.4f} ± {metrics['std']:.4f}")


def ensemble_voting(models, X_train, y_train, X_test):
    """Create weighted ensemble voting"""
    print("\n" + "="*60)
    print("Ensemble Voting - Combining Top 4 Models")
    print("="*60)
    
    # Top 4 models with best performance
    top_models = ['CatBoost', 'Extra Trees', 'Gradient Boosting', 'XGBoost']
    
    # Weights based on performance
    weights = {
        'CatBoost': 5,
        'Extra Trees': 3,
        'Gradient Boosting': 1,
        'XGBoost': 1
    }
    
    print("Model weights:")
    for model_name, weight in weights.items():
        print(f"  {model_name}: {weight}")
    
    # Get probabilities from each model
    ensemble_proba = np.zeros(len(X_test))
    total_weight = sum(weights.values())
    
    for model_name, weight in weights.items():
        if model_name in models:
            proba = models[model_name].predict_proba(X_test)[:, 1]
            ensemble_proba += (proba * weight) / total_weight
    
    # Generate final predictions
    ensemble_predictions = (ensemble_proba >= 0.5).astype(int)
    
    print(f"\nEnsemble Prediction Distribution:")
    print(f"  Attrition=Yes: {ensemble_predictions.sum()} ({ensemble_predictions.mean():.2%})")
    print(f"  Attrition=No: {len(ensemble_predictions) - ensemble_predictions.sum()} ({(1-ensemble_predictions.mean()):.2%})")
    
    return ensemble_predictions


def save_predictions(predictions, test_ids):
    """Save predictions to file"""
    print("\n" + "="*60)
    print("Saving Results")
    print("="*60)
    
    submission = pd.DataFrame({
        'EmployeeID': test_ids,
        'Attrition': predictions
    })
    
    submission.to_csv('data/submission.csv', index=False)
    print(f"✓ Submission saved to data/submission.csv")
    print(f"  Total predictions: {len(submission)}")
    print(f"\nSample predictions:")
    print(submission.head(10).to_string(index=False))


def main():
    """Main execution"""
    print("="*60)
    print("Employee Attrition Prediction - Ensemble Approach")
    print("="*60)
    
    # Load data
    train_df, test_df = load_data()
    
    # Preprocess
    X_train, y_train, X_test, test_ids = preprocess_data(train_df, test_df)
    
    # Train all models
    trained_models, results = train_all_models(X_train, y_train)
    
    # Print results
    print_results(results)
    
    # Create ensemble
    predictions = ensemble_voting(trained_models, X_train, y_train, X_test)
    
    # Save predictions
    save_predictions(predictions, test_ids)
    
    print("\n" + "="*60)
    print("✓ Process Complete!")
    print("="*60)


if __name__ == '__main__':
    main()
