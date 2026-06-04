# Employee Attrition Prediction

## What is this?
This project predicts which employees will leave the company. We analyze 21 different factors about employees (age, income, work-life balance, etc.) and use machine learning to find patterns of who stays and who leaves.

## The Goal
Find employees at risk of leaving so the company can try to keep them.

## The Data
- **Training data**: 7,811 employees (we know who left and who stayed)
- **Test data**: 2,631 employees (we need to predict if they'll leave)
- **Information about each employee**: Age, department, salary, travel requirements, job satisfaction, work-life balance, years at company, promotions, and more

## How it works
1. Load and clean employee data
2. Try different machine learning models (10 different algorithms)
3. Test each one to see which predicts best
4. Combine the best models together (called "ensemble voting")
5. Use the best combination to predict who might leave

## Models tested
- Gradient Boosting, XGBoost, LightGBM (best performers)
- Random Forest, CatBoost, Extra Trees
- Decision Trees, SVM, KNN, Logistic Regression

## Best result
Using 4 models together (weighted voting): **99.28% accuracy**
- CatBoost: 99.26%
- Extra Trees: 99.26%
- Gradient Boosting: 98.89%
- XGBoost: 98.70%

## Running the code

**Option 1: Run the best results notebook**
```bash
jupyter notebook notebooks/best_results.ipynb
```

**Option 2: Run the analysis with all models**
```bash
python scripts/test_all_models.py
```

**Option 3: Run the full ensemble optimization**
```bash
python employee_attrition.py
```

## Files
- `notebooks/` - Jupyter notebooks with analysis
- `scripts/` - Python scripts for training and testing models
- `employee_attrition.py` - Main Python script with hyperparameter tuning
- `data/` - All the training and test data
- `requirements.txt` - What you need to install

## Install dependencies
```bash
pip install -r requirements.txt
```

## Output
Final predictions saved in `data/submission.csv`:
- EmployeeID: which employee
- Attrition: 1 (will leave) or 0 (will stay)

## Scripts explained
- `test_all_models.py` - Tests 10 different models and shows which is best
- `ensemble_voting.py` - Combines top models together
- `final_ensemble.py` - Tries different ways to combine models
- `aggressive_optimization_9935.py` - Tries hard to get to 99.35% accuracy
- `employee_attrition.py` - Main script with everything
