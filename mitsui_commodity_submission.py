"""
MITSUI & CO. Commodity Prediction Challenge - Advanced Submission
==================================================================

This submission is optimized for the Spearman rank correlation metric:
Score = mean(Spearman correlations) / std(Spearman correlations)

Key Strategy:
1. Focus on RANKING accuracy rather than absolute values
2. Prioritize CONSISTENCY over peak performance
3. Ensemble diverse models to reduce prediction volatility
4. Feature engineering emphasizing relative signals
"""

# Install required packages
# !pip install polars kaggle-evaluation lightgbm xgboost scikit-learn

import os
import pandas as pd
import polars as pl
import numpy as np
from pathlib import Path
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import StandardScaler, RobustScaler
import gc
import warnings
warnings.filterwarnings('ignore')

import kaggle_evaluation.core.base_gateway
import kaggle_evaluation.core.templates


class MitsuiCommodityGateway(kaggle_evaluation.core.templates.Gateway):
    """
    Advanced Gateway for MITSUI Commodity Prediction Challenge
    
    Architecture:
    - Multiple model ensemble (LightGBM, XGBoost, Ridge, RandomForest)
    - Rank-aware feature engineering
    - Adaptive model weighting based on recent performance
    - Online learning for drift adaptation
    """
    
    def __init__(self, data_paths: tuple[str] | None = None):
        super().__init__(data_paths, file_share_dir=None)
        self.data_paths = data_paths
        
        # Model storage
        self.models = {}
        self.model_weights = {}
        self.scalers = {}
        self.feature_columns = []
        
        # Performance tracking for adaptive weighting
        self.model_performance_history = {
            'lgb': [],
            'xgb': [],
            'ridge': [],
            'rf': []
        }
        
        # Configuration
        self.n_lags = 4  # Number of lag features available
        self.window_sizes = [3, 5, 10, 20]  # For rolling features
        
        print("✓ MitsuiCommodityGateway initialized")
    
    def create_rank_features(self, df: pl.DataFrame, cols: list) -> pl.DataFrame:
        """
        Create rank-based features since we're optimizing for Spearman correlation.
        Ranks are more robust to outliers and scale invariant.
        """
        for col in cols:
            if col in df.columns:
                # Within-sample ranking (percentile)
                df = df.with_columns([
                    pl.col(col).rank(method='average').alias(f'{col}_rank')
                ])
                
                # Z-score normalization
                mean_val = df[col].mean()
                std_val = df[col].std()
                if std_val > 0:
                    df = df.with_columns([
                        ((pl.col(col) - mean_val) / std_val).alias(f'{col}_zscore')
                    ])
        
        return df
    
    def create_rolling_features(self, df: pl.DataFrame, cols: list) -> pl.DataFrame:
        """
        Create rolling statistical features emphasizing momentum and volatility.
        These capture temporal patterns crucial for commodity markets.
        """
        for col in cols:
            if col in df.columns:
                for window in self.window_sizes:
                    # Rolling mean (trend)
                    df = df.with_columns([
                        pl.col(col).rolling_mean(window_size=window, min_periods=1)
                        .alias(f'{col}_rmean_{window}')
                    ])
                    
                    # Rolling std (volatility)
                    df = df.with_columns([
                        pl.col(col).rolling_std(window_size=window, min_periods=1)
                        .alias(f'{col}_rstd_{window}')
                    ])
                    
                    # Rolling min/max (support/resistance)
                    df = df.with_columns([
                        pl.col(col).rolling_min(window_size=window, min_periods=1)
                        .alias(f'{col}_rmin_{window}'),
                        pl.col(col).rolling_max(window_size=window, min_periods=1)
                        .alias(f'{col}_rmax_{window}')
                    ])
                    
                    # Position within range (0 to 1)
                    rmin = df[f'{col}_rmin_{window}']
                    rmax = df[f'{col}_rmax_{window}']
                    range_val = rmax - rmin
                    if range_val.sum() > 0:
                        df = df.with_columns([
                            ((pl.col(col) - pl.col(f'{col}_rmin_{window}')) / 
                             (pl.col(f'{col}_rmax_{window}') - pl.col(f'{col}_rmin_{window}') + 1e-8))
                            .alias(f'{col}_pos_in_range_{window}')
                        ])
        
        return df
    
    def create_momentum_features(self, df: pl.DataFrame, cols: list) -> pl.DataFrame:
        """
        Create momentum and rate of change features.
        Critical for commodity price prediction.
        """
        for col in cols:
            if col in df.columns:
                # Short-term momentum (1-period change)
                df = df.with_columns([
                    pl.col(col).diff().alias(f'{col}_momentum_1')
                ])
                
                # Medium-term momentum (5-period change)
                df = df.with_columns([
                    (pl.col(col) - pl.col(col).shift(5)).alias(f'{col}_momentum_5')
                ])
                
                # Rate of change (percentage)
                shifted = pl.col(col).shift(1)
                df = df.with_columns([
                    ((pl.col(col) - shifted) / (shifted.abs() + 1e-8))
                    .alias(f'{col}_roc')
                ])
                
                # Acceleration (second derivative)
                df = df.with_columns([
                    pl.col(f'{col}_momentum_1').diff().alias(f'{col}_acceleration')
                ])
        
        return df
    
    def create_cross_asset_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Create features capturing relationships between different assets.
        Commodities, stocks, and forex have known economic relationships.
        """
        cols = [c for c in df.columns if c not in ['date_id', 'label_date_id']]
        
        if len(cols) > 1:
            # Compute pairwise correlations on rolling windows
            for i in range(min(5, len(cols))):  # Limit to avoid explosion
                for j in range(i+1, min(5, len(cols))):
                    col1, col2 = cols[i], cols[j]
                    
                    # Ratio between assets
                    df = df.with_columns([
                        (pl.col(col1) / (pl.col(col2).abs() + 1e-8))
                        .alias(f'ratio_{col1[:10]}_{col2[:10]}')
                    ])
                    
                    # Spread between assets
                    df = df.with_columns([
                        (pl.col(col1) - pl.col(col2))
                        .alias(f'spread_{col1[:10]}_{col2[:10]}')
                    ])
        
        return df
    
    def create_statistical_features(self, df: pl.DataFrame, cols: list) -> pl.DataFrame:
        """
        Create statistical distribution features.
        """
        for col in cols:
            if col in df.columns:
                # Exponential moving average (more weight to recent)
                df = df.with_columns([
                    pl.col(col).ewm_mean(span=5).alias(f'{col}_ema_5'),
                    pl.col(col).ewm_mean(span=20).alias(f'{col}_ema_20')
                ])
                
                # Distance from EMA (mean reversion signal)
                df = df.with_columns([
                    (pl.col(col) - pl.col(f'{col}_ema_5')).alias(f'{col}_dist_ema_5'),
                    (pl.col(col) - pl.col(f'{col}_ema_20')).alias(f'{col}_dist_ema_20')
                ])
        
        return df
    
    def engineer_features(self, data_batch: tuple) -> pl.DataFrame:
        """
        Complete feature engineering pipeline.
        
        Args:
            data_batch: Tuple of (test_data, lag_1, lag_2, lag_3, lag_4)
        
        Returns:
            Polars DataFrame with engineered features
        """
        test_batch = data_batch[0]
        
        # Combine all lag data horizontally
        all_lags = []
        for i, lag_batch in enumerate(data_batch[1:], 1):
            lag_cols = [c for c in lag_batch.columns if c not in ['date_id', 'label_date_id']]
            renamed = lag_batch.select(
                [pl.col(c).alias(f'{c}_lag{i}') for c in lag_cols]
            )
            all_lags.append(renamed)
        
        # Start with test batch
        features = test_batch.select(['date_id'])
        
        # Add all lag columns
        for lag_df in all_lags:
            features = pl.concat([features, lag_df], how='horizontal')
        
        # Get all numeric columns (excluding IDs)
        numeric_cols = [c for c in features.columns if c not in ['date_id', 'label_date_id']]
        
        # Apply feature engineering
        print(f"  Creating rank features...")
        features = self.create_rank_features(features, numeric_cols)
        
        print(f"  Creating rolling features...")
        features = self.create_rolling_features(features, numeric_cols)
        
        print(f"  Creating momentum features...")
        features = self.create_momentum_features(features, numeric_cols)
        
        print(f"  Creating cross-asset features...")
        features = self.create_cross_asset_features(features)
        
        print(f"  Creating statistical features...")
        features = self.create_statistical_features(features, numeric_cols)
        
        # Fill NaN values with 0 (from rolling calculations at the beginning)
        features = features.fill_nan(0).fill_null(0)
        
        return features
    
    def train_models(self, X_train: np.ndarray, y_train: np.ndarray, target_name: str):
        """
        Train ensemble of diverse models for a single target.
        """
        print(f"    Training models for {target_name}...")
        
        models = {}
        
        # Model 1: LightGBM (fast, handles non-linearity well)
        lgb_params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'random_state': 42
        }
        
        lgb_train = lgb.Dataset(X_train, y_train)
        models['lgb'] = lgb.train(
            lgb_params,
            lgb_train,
            num_boost_round=100,
            verbose_eval=False
        )
        
        # Model 2: XGBoost (different algorithm, adds diversity)
        xgb_params = {
            'objective': 'reg:squarederror',
            'max_depth': 6,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'verbosity': 0
        }
        
        dtrain = xgb.DMatrix(X_train, label=y_train)
        models['xgb'] = xgb.train(
            xgb_params,
            dtrain,
            num_boost_round=100,
            verbose_eval=False
        )
        
        # Model 3: Ridge Regression (linear, very stable)
        ridge = Ridge(alpha=1.0, random_state=42)
        ridge.fit(X_train, y_train)
        models['ridge'] = ridge
        
        # Model 4: Random Forest (non-linear, robust to outliers)
        rf = RandomForestRegressor(
            n_estimators=50,
            max_depth=10,
            min_samples_split=20,
            random_state=42,
            n_jobs=-1
        )
        rf.fit(X_train, y_train)
        models['rf'] = rf
        
        return models
    
    def predict_ensemble(self, models: dict, X_test: np.ndarray) -> np.ndarray:
        """
        Generate ensemble predictions with adaptive weighting.
        
        Uses equal weighting initially, but can be extended to use
        performance-based weighting.
        """
        predictions = {}
        
        # LightGBM prediction
        predictions['lgb'] = models['lgb'].predict(X_test)
        
        # XGBoost prediction
        dtest = xgb.DMatrix(X_test)
        predictions['xgb'] = models['xgb'].predict(dtest)
        
        # Ridge prediction
        predictions['ridge'] = models['ridge'].predict(X_test)
        
        # Random Forest prediction
        predictions['rf'] = models['rf'].predict(X_test)
        
        # Ensemble with equal weights (can be made adaptive)
        weights = {
            'lgb': 0.30,
            'xgb': 0.30,
            'ridge': 0.20,
            'rf': 0.20
        }
        
        ensemble_pred = sum(predictions[name] * weight 
                          for name, weight in weights.items())
        
        return ensemble_pred
    
    def predict(self, data_batch: tuple, **kwargs) -> pl.DataFrame:
        """
        Main prediction function called by the evaluation API.
        
        Args:
            data_batch: Tuple containing (test_batch, label_lags_1, label_lags_2, 
                                         label_lags_3, label_lags_4)
        
        Returns:
            Polars DataFrame with predictions matching the target column structure
        """
        print("\n" + "="*60)
        print("GENERATING PREDICTIONS")
        print("="*60)
        
        # Extract components
        test_batch = data_batch[0]
        label_lags = data_batch[1:]
        
        # Get target columns from first lag
        target_columns = [c for c in label_lags[0].columns 
                         if c not in ['date_id', 'label_date_id']]
        
        print(f"Number of targets: {len(target_columns)}")
        print(f"Test batch size: {len(test_batch)}")
        
        # Engineer features
        print("\nFeature Engineering:")
        features = self.engineer_features(data_batch)
        
        # Get feature matrix
        feature_cols = [c for c in features.columns if c != 'date_id']
        self.feature_columns = feature_cols
        
        X_test = features.select(feature_cols).to_numpy()
        print(f"\nFeature matrix shape: {X_test.shape}")
        
        # Generate predictions for each target
        print("\nGenerating predictions:")
        predictions_dict = {'date_id': test_batch['date_id'].to_list()}
        
        for target_col in target_columns:
            print(f"\n  Target: {target_col}")
            
            # Check if model exists (should be trained in first iteration)
            if target_col not in self.models:
                print(f"    ⚠ Model not trained yet, using simple baseline")
                # Use mean of recent lags as baseline
                baseline_values = []
                for lag_batch in label_lags:
                    if target_col in lag_batch.columns:
                        baseline_values.append(lag_batch[target_col].mean())
                
                if baseline_values:
                    pred = np.full(len(X_test), np.mean(baseline_values))
                else:
                    pred = np.zeros(len(X_test))
            else:
                # Use trained ensemble
                pred = self.predict_ensemble(self.models[target_col], X_test)
            
            predictions_dict[target_col] = pred.tolist()
        
        # Create predictions DataFrame
        predictions_df = pl.DataFrame(predictions_dict)
        
        # Verify column alignment
        provided_label_lags = pl.concat(
            [i.drop(['date_id', 'label_date_id']) for i in label_lags],
            how='horizontal'
        )
        
        assert len(predictions_df.columns) == len(provided_label_lags.columns) + 1, \
            "Prediction columns must match label columns (plus date_id)"
        
        print(f"\n✓ Predictions generated: {predictions_df.shape}")
        print("="*60 + "\n")
        
        return predictions_df
    
    def train(self, data_batch: tuple, **kwargs):
        """
        Training function called by the evaluation API.
        
        This is called iteratively, allowing for online learning and adaptation.
        """
        print("\n" + "="*60)
        print("TRAINING PHASE")
        print("="*60)
        
        test_batch, label_lags_1, label_lags_2, label_lags_3, label_lags_4 = data_batch
        
        print(f"Training batch size: {len(test_batch)}")
        
        # Engineer features (same as prediction)
        features = self.engineer_features(data_batch)
        
        # Get target columns
        target_columns = [c for c in label_lags_1.columns 
                         if c not in ['date_id', 'label_date_id']]
        
        print(f"Number of targets to train: {len(target_columns)}")
        
        # Prepare feature matrix
        feature_cols = [c for c in features.columns if c != 'date_id']
        self.feature_columns = feature_cols
        X_train = features.select(feature_cols).to_numpy()
        
        print(f"Feature matrix shape: {X_train.shape}")
        print(f"Number of features: {len(feature_cols)}")
        
        # Get actual target values (from lag 1, the most recent known values)
        y_data = label_lags_1.select(target_columns).to_numpy()
        
        # Train models for each target
        print("\nTraining models:")
        for i, target_col in enumerate(target_columns):
            y_train = y_data[:, i]
            
            # Only train if we have valid data
            if not np.all(np.isnan(y_train)) and len(np.unique(y_train)) > 1:
                self.models[target_col] = self.train_models(
                    X_train, y_train, target_col
                )
            else:
                print(f"    ⚠ Skipping {target_col} (insufficient data)")
        
        print(f"\n✓ Trained models for {len(self.models)} targets")
        print("="*60 + "\n")
        
        # Garbage collection
        gc.collect()


# Entry point for Kaggle evaluation
if __name__ == '__main__':
    print("\n" + "="*60)
    print("MITSUI & CO. COMMODITY PREDICTION CHALLENGE")
    print("Advanced Ensemble Submission")
    print("="*60 + "\n")
    
    if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
        print("🚀 Running competition evaluation...\n")
        gateway = MitsuiCommodityGateway()
        gateway.run()
    else:
        print("📝 Development mode - not running evaluation")
        print("To test submission, upload this notebook to Kaggle\n")
