# Local Development & Validation Guide

This guide explains how to develop, test, and validate your solution locally before submitting to Kaggle.

## 🎯 Development Workflow

```
1. Download Data → 2. Local EDA → 3. Feature Dev → 4. Model Training → 5. Validation → 6. Submission
```

---

## 📥 Step 1: Download Competition Data

### Option A: Kaggle CLI
```bash
# Install Kaggle CLI
pip install kaggle

# Download data
kaggle competitions download -c mitsui-commodity-prediction-challenge

# Unzip
unzip mitsui-commodity-prediction-challenge.zip -d data/
```

### Option B: Manual Download
1. Visit competition page
2. Go to "Data" tab
3. Download all files
4. Extract to `data/` directory

### Expected Data Structure
```
data/
├── train.csv              # Historical training data
├── test.csv               # Test set (for API)
├── sample_submission.csv  # Submission format reference
└── supplemental_data/     # Additional data files
```

---

## 📊 Step 2: Exploratory Data Analysis

Create `notebooks/01_eda.ipynb`:

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
train = pd.read_csv('data/train.csv')

# Basic info
print(f"Train shape: {train.shape}")
print(f"Columns: {train.columns.tolist()}")
print(f"Date range: {train['date'].min()} to {train['date'].max()}")

# Check for missing values
missing = train.isnull().sum()
print(f"\nMissing values:\n{missing[missing > 0]}")

# Summary statistics
print(f"\nSummary statistics:\n{train.describe()}")

# Visualize target distributions
target_cols = [c for c in train.columns if c.startswith('target_')]
fig, axes = plt.subplots(len(target_cols)//3 + 1, 3, figsize=(15, 10))
for i, col in enumerate(target_cols):
    ax = axes.flatten()[i]
    train[col].hist(bins=50, ax=ax)
    ax.set_title(col)
plt.tight_layout()
plt.show()

# Check temporal patterns
train['date'] = pd.to_datetime(train['date'])
train.set_index('date', inplace=True)

# Plot time series for a few targets
sample_targets = target_cols[:5]
train[sample_targets].plot(figsize=(15, 8), alpha=0.7)
plt.title("Target Time Series (Sample)")
plt.legend(loc='best')
plt.show()

# Correlation matrix
corr_matrix = train[target_cols].corr()
plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, cmap='coolwarm', center=0)
plt.title("Target Correlation Matrix")
plt.show()
```

### Key Questions to Answer

1. **Data Quality**
   - Missing values? How much? Patterns?
   - Outliers? Extreme values?
   - Data consistency across time?

2. **Target Characteristics**
   - How many targets?
   - Distributions (normal, skewed, heavy-tailed)?
   - Ranges and scales?

3. **Temporal Patterns**
   - Trends (upward, downward, cyclical)?
   - Seasonality?
   - Regime changes (crises, bull markets)?

4. **Cross-Sectional Patterns**
   - Which targets are correlated?
   - Which are independent?
   - Any factor structure?

---

## 🛠️ Step 3: Feature Engineering Development

Create `notebooks/02_feature_engineering.ipynb`:

```python
import polars as pl
import numpy as np

def create_features(df):
    """
    Test feature engineering pipeline locally
    """
    # Convert to Polars for speed
    df_pl = pl.from_pandas(df)
    
    # 1. Rank features
    for col in df_pl.columns:
        if col not in ['date_id']:
            df_pl = df_pl.with_columns([
                pl.col(col).rank().alias(f'{col}_rank')
            ])
    
    # 2. Rolling features
    for col in df_pl.columns:
        if col not in ['date_id'] and not col.endswith('_rank'):
            for window in [3, 5, 10]:
                df_pl = df_pl.with_columns([
                    pl.col(col).rolling_mean(window).alias(f'{col}_rmean_{window}'),
                    pl.col(col).rolling_std(window).alias(f'{col}_rstd_{window}')
                ])
    
    # 3. Momentum features
    for col in df_pl.columns:
        if col not in ['date_id'] and not col.endswith(('_rank', '_rmean', '_rstd')):
            df_pl = df_pl.with_columns([
                pl.col(col).diff().alias(f'{col}_momentum_1')
            ])
    
    # Fill NaNs
    df_pl = df_pl.fill_nan(0).fill_null(0)
    
    return df_pl

# Test on sample data
sample = train.head(100)
features = create_features(sample)

print(f"Original columns: {sample.shape[1]}")
print(f"Feature columns: {features.shape[1]}")
print(f"Feature expansion: {features.shape[1] / sample.shape[1]:.1f}x")

# Check for issues
assert not features.null_count().sum_horizontal()[0] > 0, "Found NaN values!"
print("✓ No NaN values")

# Validate feature ranges
numeric_cols = [c for c in features.columns if c != 'date_id']
for col in numeric_cols[:10]:  # Check first 10
    min_val = features[col].min()
    max_val = features[col].max()
    print(f"{col}: [{min_val:.2f}, {max_val:.2f}]")
```

### Feature Validation Checklist

- [ ] No NaN or Inf values
- [ ] Feature ranges are reasonable
- [ ] No lookahead bias (only use past data)
- [ ] Computation time acceptable
- [ ] Memory usage reasonable

---

## 🤖 Step 4: Model Training & Validation

Create `notebooks/03_model_validation.ipynb`:

```python
import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from scipy.stats import spearmanr
import numpy as np

def temporal_cross_validation(X, y, n_splits=5):
    """
    Time series cross-validation
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        print(f"\nFold {fold + 1}/{n_splits}")
        
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Train LightGBM
        lgb_params = {
            'objective': 'regression',
            'metric': 'rmse',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'verbose': -1
        }
        
        lgb_train = lgb.Dataset(X_train, y_train)
        model = lgb.train(lgb_params, lgb_train, num_boost_round=100)
        
        # Predict
        y_pred = model.predict(X_test)
        
        # Calculate Spearman correlation
        rho, pval = spearmanr(y_test, y_pred)
        scores.append(rho)
        
        print(f"  Spearman: {rho:.4f} (p={pval:.4f})")
    
    scores = np.array(scores)
    mean_score = scores.mean()
    std_score = scores.std()
    metric = mean_score / (std_score + 1e-8)
    
    print(f"\n{'='*50}")
    print(f"CV Results:")
    print(f"  Mean Spearman: {mean_score:.4f}")
    print(f"  Std Spearman:  {std_score:.4f}")
    print(f"  Metric:        {metric:.4f}")
    print(f"{'='*50}")
    
    return metric, scores

# Load features and targets
features = ...  # Your feature matrix
targets = ...   # Your target variables

# Run validation for first target
X = features.to_numpy()
y = targets[:, 0]  # First target

metric, scores = temporal_cross_validation(X, y, n_splits=5)

# Visualize fold performance
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
plt.bar(range(1, len(scores) + 1), scores)
plt.axhline(scores.mean(), color='r', linestyle='--', label=f'Mean: {scores.mean():.3f}')
plt.xlabel('Fold')
plt.ylabel('Spearman Correlation')
plt.title('Cross-Validation Performance')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

### Validation Best Practices

1. **Always use time-based splits** (not random)
2. **Validate on multiple folds** (at least 3-5)
3. **Check both mean and std** of performance
4. **Look for degradation** over time (concept drift)
5. **Validate all targets**, not just one

---

## 🔬 Step 5: Metric Analysis

Create `notebooks/04_metric_analysis.ipynb`:

```python
def analyze_competition_metric(predictions_by_period, actuals_by_period):
    """
    Analyze the competition metric in detail
    """
    correlations = []
    
    for pred, actual in zip(predictions_by_period, actuals_by_period):
        rho, _ = spearmanr(pred, actual)
        correlations.append(rho)
    
    corr_array = np.array(correlations)
    
    mean_corr = corr_array.mean()
    std_corr = corr_array.std()
    metric = mean_corr / (std_corr + 1e-8)
    
    print("="*60)
    print("COMPETITION METRIC ANALYSIS")
    print("="*60)
    print(f"Number of periods: {len(correlations)}")
    print(f"\nSpearman Correlations:")
    print(f"  Mean:     {mean_corr:.4f}")
    print(f"  Std:      {std_corr:.4f}")
    print(f"  Min:      {corr_array.min():.4f}")
    print(f"  Q1:       {np.percentile(corr_array, 25):.4f}")
    print(f"  Median:   {np.median(corr_array):.4f}")
    print(f"  Q3:       {np.percentile(corr_array, 75):.4f}")
    print(f"  Max:      {corr_array.max():.4f}")
    print(f"\n{'='*60}")
    print(f"FINAL METRIC: {metric:.4f}")
    print(f"{'='*60}")
    
    # Plot distribution
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Histogram
    axes[0].hist(corr_array, bins=20, edgecolor='black', alpha=0.7)
    axes[0].axvline(mean_corr, color='r', linestyle='--', label=f'Mean: {mean_corr:.3f}')
    axes[0].axvline(mean_corr - std_corr, color='orange', linestyle=':', 
                    label=f'Mean ± Std')
    axes[0].axvline(mean_corr + std_corr, color='orange', linestyle=':')
    axes[0].set_xlabel('Spearman Correlation')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Distribution of Correlations')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Time series
    axes[1].plot(corr_array, marker='o', alpha=0.7)
    axes[1].axhline(mean_corr, color='r', linestyle='--', label=f'Mean: {mean_corr:.3f}')
    axes[1].fill_between(range(len(corr_array)), 
                         mean_corr - std_corr, 
                         mean_corr + std_corr, 
                         alpha=0.2, color='orange', label='±1 Std')
    axes[1].set_xlabel('Period')
    axes[1].set_ylabel('Spearman Correlation')
    axes[1].set_title('Correlation Over Time')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Identify problematic periods
    bad_periods = np.where(corr_array < 0.2)[0]
    if len(bad_periods) > 0:
        print(f"\n⚠️  Warning: {len(bad_periods)} periods with correlation < 0.2")
        print(f"Period indices: {bad_periods.tolist()[:10]}")
        print("Consider investigating these periods for regime changes")
    
    return {
        'metric': metric,
        'mean': mean_corr,
        'std': std_corr,
        'correlations': corr_array
    }

# Example usage
# predictions_list = [pred_period1, pred_period2, ...]
# actuals_list = [actual_period1, actual_period2, ...]
# results = analyze_competition_metric(predictions_list, actuals_list)
```

---

## 🚀 Step 6: Preparing for Submission

### Submission Checklist

- [ ] Code runs without errors on Kaggle kernel
- [ ] All required packages are imported
- [ ] No hardcoded paths (use Kaggle paths)
- [ ] Internet is disabled (if required by competition)
- [ ] Notebook completes within time limit (8 hours)
- [ ] Output format matches competition requirements
- [ ] Gateway class properly implemented
- [ ] No data leakage
- [ ] Deterministic results (set random seeds)

### Converting Local Code to Kaggle Submission

```python
# Local development
if __name__ == '__main__':
    # Your local testing code
    data = load_local_data()
    model = train_model(data)
    predictions = model.predict(test_data)

# Kaggle submission
if __name__ == '__main__':
    if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
        print("Running competition evaluation...")
        gateway = MitsuiCommodityGateway()
        gateway.run()
    else:
        print("Development mode")
        # Your local testing code here
```

### Testing Locally Before Submission

```python
# Create mock evaluation environment
class MockEvaluationAPI:
    """
    Simulate Kaggle evaluation API locally
    """
    def __init__(self, data):
        self.data = data
        self.predictions_log = []
    
    def get_batch(self, idx):
        # Return batch of data
        return self.data[idx]
    
    def submit_predictions(self, predictions):
        # Store predictions
        self.predictions_log.append(predictions)
        
        # Calculate score
        actual = self.get_actual_for_batch(idx)
        rho = spearmanr(predictions, actual).correlation
        print(f"Batch score: {rho:.4f}")

# Test gateway with mock API
mock_api = MockEvaluationAPI(local_data)
gateway = MitsuiCommodityGateway()

# Simulate evaluation loop
for idx in range(n_batches):
    batch = mock_api.get_batch(idx)
    
    # Train (if applicable)
    if idx > 0:
        gateway.train(batch)
    
    # Predict
    predictions = gateway.predict(batch)
    mock_api.submit_predictions(predictions)

# Analyze results
all_predictions = mock_api.predictions_log
# ... analyze metric ...
```

---

## 📈 Experiment Tracking

### Create Experiment Log

```markdown
# Experiment Log

## Experiment 1: Baseline
- Date: 2025-01-01
- Model: LightGBM only
- Features: Lag features only (no engineering)
- CV Score: 0.15
- Notes: Fast but underperforms

## Experiment 2: Add Rolling Features
- Date: 2025-01-02
- Model: LightGBM only
- Features: Lag + Rolling (3, 5, 10, 20)
- CV Score: 0.22 (+47%)
- Notes: Significant improvement, slightly slower

## Experiment 3: Ensemble
- Date: 2025-01-03
- Model: LGB + XGB + Ridge + RF
- Features: Lag + Rolling
- CV Score: 0.28 (+27%)
- Notes: Much better stability (std reduced by 40%)

## Experiment 4: Full Feature Engineering
- Date: 2025-01-04
- Model: LGB + XGB + Ridge + RF
- Features: All (Lag, Rank, Rolling, Momentum, Cross-asset, Statistical)
- CV Score: 0.32 (+14%)
- Notes: Best performance, takes longer to run

## Experiment 5: Hyperparameter Tuning
- Date: 2025-01-05
- Model: Tuned ensemble
- Features: All
- CV Score: 0.34 (+6%)
- Notes: Marginal improvement, risk of overfitting
```

### Tracking Template

```python
import json
from datetime import datetime

def log_experiment(experiment_name, config, results):
    """
    Log experiment results to JSON file
    """
    log_entry = {
        'timestamp': datetime.now().isoformat(),
        'experiment_name': experiment_name,
        'config': config,
        'results': results
    }
    
    # Append to log file
    with open('experiments.json', 'a') as f:
        json.dump(log_entry, f)
        f.write('\n')
    
    print(f"✓ Logged experiment: {experiment_name}")

# Usage
config = {
    'model': 'ensemble',
    'features': ['lag', 'rolling', 'momentum'],
    'ensemble_weights': [0.3, 0.3, 0.2, 0.2]
}

results = {
    'cv_score': 0.32,
    'mean_spearman': 0.55,
    'std_spearman': 0.17,
    'training_time': 120  # seconds
}

log_experiment('Experiment_4_Full_Features', config, results)
```

---

## 🐛 Debugging Common Issues

### Issue 1: Memory Error

**Symptom**: Kernel crashes or memory error
**Solution**:
```python
# Reduce feature count
self.window_sizes = [5, 10]  # Instead of [3, 5, 10, 20]

# Limit cross-asset features
max_pairs = 20  # Instead of all combinations

# Use garbage collection
import gc
gc.collect()

# Use Polars instead of Pandas
import polars as pl
```

### Issue 2: Slow Execution

**Symptom**: Takes too long to run
**Solution**:
```python
# Reduce model complexity
lgb_params = {
    'num_leaves': 15,  # Instead of 31
    'num_boost_round': 50  # Instead of 100
}

# Parallelize where possible
rf = RandomForestRegressor(n_jobs=-1)

# Cache intermediate results
@lru_cache(maxsize=128)
def compute_features(data_hash):
    # Expensive computation
    return features
```

### Issue 3: NaN Predictions

**Symptom**: Predictions contain NaN
**Solution**:
```python
# Check feature matrix
assert not np.any(np.isnan(X)), "Features contain NaN!"

# Check model output
predictions = model.predict(X)
if np.any(np.isnan(predictions)):
    print("⚠️ NaN predictions detected!")
    predictions = np.nan_to_num(predictions, nan=0.0)
```

### Issue 4: Wrong Output Format

**Symptom**: Submission fails validation
**Solution**:
```python
# Verify column alignment
assert len(prediction_cols) == len(target_cols), "Column mismatch!"

# Verify row count
assert len(predictions) == len(test_batch), "Row count mismatch!"

# Verify no missing values
assert not predictions.isnull().any().any(), "Contains null!"
```

---

## 📚 Additional Resources

### Recommended Reading
1. [Kaggle Time Series Guide](https://www.kaggle.com/learn/time-series)
2. [Feature Engineering Best Practices](https://www.kaggle.com/learn/feature-engineering)
3. [Ensemble Methods](https://www.kaggle.com/learn/machine-learning-competitions)

### Useful Notebooks (Public)
1. EDA notebooks on competition page
2. Baseline submissions
3. Feature engineering examples

### Tools & Libraries
- `polars`: Fast DataFrame operations
- `lightgbm`: Gradient boosting
- `optuna`: Hyperparameter tuning
- `sklearn`: Standard ML tools

---

## ✅ Pre-Submission Checklist

### Code Quality
- [ ] No hardcoded paths
- [ ] All imports at top
- [ ] No print statements in production code (use logging)
- [ ] Code is commented
- [ ] Functions have docstrings

### Validation
- [ ] Temporal cross-validation performed
- [ ] Metric analysis completed
- [ ] No data leakage verified
- [ ] Edge cases tested

### Performance
- [ ] Runs within time limit
- [ ] Memory usage acceptable
- [ ] No unnecessary computations

### Submission
- [ ] Output format verified
- [ ] Submission file created
- [ ] Test on Kaggle environment
- [ ] Monitor leaderboard

---

## 🎯 Success Metrics

### Local Validation Targets

| Metric | Target | Stretch Goal |
|--------|--------|--------------|
| Mean Spearman | > 0.45 | > 0.60 |
| Std Spearman | < 0.20 | < 0.15 |
| Competition Score | > 0.25 | > 0.35 |
| Training Time | < 60 min | < 30 min |
| Memory Usage | < 8 GB | < 4 GB |

### Leaderboard Goals

- **Bronze Medal**: Top 40%
- **Silver Medal**: Top 20%
- **Gold Medal**: Top 10%

---

Good luck with your submission! 🚀

Remember: **Iterate quickly, validate rigorously, submit confidently!**
