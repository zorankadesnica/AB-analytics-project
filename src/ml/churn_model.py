"""
Churn Prediction ML Pipeline

Production-ready machine learning pipeline for predicting player churn.
Includes:
- Feature engineering specific to player behavior
- Cross-validated model training
- Hyperparameter tuning
- Model interpretation with SHAP
- Prediction serving utilities

Designed to be deployed as a standalone model or integrated into
larger data pipelines.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import (
    train_test_split, 
    StratifiedKFold, 
    GridSearchCV,
    cross_val_score
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix
)
from sklearn.pipeline import Pipeline
import warnings
from loguru import logger


@dataclass
class ModelConfig:
    """Configuration for model training."""
    model_type: str = "gradient_boosting"
    test_size: float = 0.2
    cv_folds: int = 5
    random_state: int = 42
    tune_hyperparameters: bool = True
    n_jobs: int = -1


@dataclass 
class FeatureConfig:
    """Configuration for feature engineering."""
    # Engagement features
    include_session_features: bool = True
    include_spending_features: bool = True
    include_trend_features: bool = True
    include_segment_encoding: bool = True
    
    # Time windows for aggregation
    time_windows: List[int] = field(default_factory=lambda: [7, 14, 30])


class ChurnFeatureEngineer:
    """
    Feature engineering for churn prediction.
    
    Transforms raw event logs into ML-ready features that capture:
    - Engagement intensity and patterns
    - Spending behavior and velocity
    - Lifecycle stage and trajectory
    - Session characteristics
    """
    
    def __init__(self, config: Optional[FeatureConfig] = None):
        self.config = config or FeatureConfig()
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.feature_names: List[str] = []
    
    def fit_transform(self, event_log: pd.DataFrame) -> pd.DataFrame:
        """
        Generate features from event log and fit any encoders.
        
        Args:
            event_log: DataFrame with columns:
                - player_id
                - day
                - is_active
                - sessions
                - session_time_minutes
                - spend
                - segment
                - is_churned
        
        Returns:
            DataFrame with one row per player and engineered features
        """
        features = self._aggregate_player_features(event_log)
        
        # Add time-windowed features
        if self.config.include_trend_features:
            features = self._add_trend_features(event_log, features)
        
        # Encode categorical features
        if self.config.include_segment_encoding:
            features = self._encode_categoricals(features, fit=True)
        
        self.feature_names = [c for c in features.columns 
                            if c not in ['player_id', 'is_churned']]
        
        return features
    
    def transform(self, event_log: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using fitted encoders."""
        features = self._aggregate_player_features(event_log)
        
        if self.config.include_trend_features:
            features = self._add_trend_features(event_log, features)
        
        if self.config.include_segment_encoding:
            features = self._encode_categoricals(features, fit=False)
        
        return features
    
    def _aggregate_player_features(self, event_log: pd.DataFrame) -> pd.DataFrame:
        """Compute aggregate statistics per player."""
        
        agg_dict = {
            'day': ['min', 'max', 'nunique'],
            'is_active': ['sum', 'mean'],
            'sessions': ['sum', 'mean', 'std', 'max'],
            'session_time_minutes': ['sum', 'mean', 'std', 'max'],
            'spend': ['sum', 'mean', 'std', 'max', 'count'],
            'segment': 'first',
            'is_churned': 'last'
        }
        
        features = event_log.groupby('player_id').agg(agg_dict)
        features.columns = ['_'.join(col).strip('_') for col in features.columns]
        features = features.reset_index()
        
        # Fill NaN in std columns (happens with single observation)
        std_cols = [c for c in features.columns if 'std' in c]
        features[std_cols] = features[std_cols].fillna(0)
        
        # Derived features
        features['tenure_days'] = features['day_max'] - features['day_min'] + 1
        features['activity_rate'] = features['is_active_sum'] / features['tenure_days']
        features['sessions_per_active_day'] = (
            features['sessions_sum'] / features['is_active_sum'].clip(lower=1)
        )
        features['time_per_session'] = (
            features['session_time_minutes_sum'] / features['sessions_sum'].clip(lower=1)
        )
        features['is_spender'] = (features['spend_sum'] > 0).astype(int)
        features['spend_per_session'] = (
            features['spend_sum'] / features['sessions_sum'].clip(lower=1)
        )
        features['spend_per_active_day'] = (
            features['spend_sum'] / features['is_active_sum'].clip(lower=1)
        )
        
        # Engagement variability (coefficient of variation)
        features['session_cv'] = (
            features['sessions_std'] / features['sessions_mean'].clip(lower=0.1)
        )
        
        return features
    
    def _add_trend_features(
        self, 
        event_log: pd.DataFrame, 
        features: pd.DataFrame
    ) -> pd.DataFrame:
        """Add features capturing temporal trends."""
        
        max_day = event_log['day'].max()
        mid_day = max_day // 2
        
        # First half vs second half comparison
        first_half = event_log[event_log['day'] <= mid_day].groupby('player_id').agg({
            'is_active': 'sum',
            'sessions': 'sum',
            'spend': 'sum'
        }).add_suffix('_first_half')
        
        second_half = event_log[event_log['day'] > mid_day].groupby('player_id').agg({
            'is_active': 'sum',
            'sessions': 'sum', 
            'spend': 'sum'
        }).add_suffix('_second_half')
        
        features = features.merge(first_half, on='player_id', how='left')
        features = features.merge(second_half, on='player_id', how='left')
        
        # Fill NaN (player might not have activity in one half)
        for suffix in ['_first_half', '_second_half']:
            cols = [c for c in features.columns if c.endswith(suffix)]
            features[cols] = features[cols].fillna(0)
        
        # Trend calculations - using correct column names
        features['engagement_trend'] = (
            features['is_active_second_half'] - features['is_active_first_half']
        )
        features['session_trend'] = (
            features['sessions_second_half'] - features['sessions_first_half']
        )
        features['spend_trend'] = (
            features['spend_second_half'] - features['spend_first_half']
        )
        
        # Recency features
        last_active = event_log[event_log['is_active']].groupby('player_id')['day'].max()
        features['days_since_last_active'] = max_day - features['player_id'].map(last_active).fillna(0)
        
        # Last session features
        last_session = event_log[event_log['is_active']].groupby('player_id').agg({
            'sessions': 'last',
            'session_time_minutes': 'last',
            'spend': 'last'
        }).add_prefix('last_')
        
        features = features.merge(last_session, on='player_id', how='left')
        features[['last_sessions', 'last_session_time_minutes', 'last_spend']] = \
            features[['last_sessions', 'last_session_time_minutes', 'last_spend']].fillna(0)
        
        return features
    
    def _encode_categoricals(
        self, 
        features: pd.DataFrame, 
        fit: bool = True
    ) -> pd.DataFrame:
        """Encode categorical features."""
        
        if 'segment_first' in features.columns:
            if fit:
                le = LabelEncoder()
                features['segment_encoded'] = le.fit_transform(features['segment_first'])
                self.label_encoders['segment'] = le
            else:
                le = self.label_encoders['segment']
                # Handle unseen categories
                features['segment_encoded'] = features['segment_first'].apply(
                    lambda x: le.transform([x])[0] if x in le.classes_ else -1
                )
            
            # One-hot encoding for segments
            segment_dummies = pd.get_dummies(
                features['segment_first'], 
                prefix='segment'
            ).astype(int)
            features = pd.concat([features, segment_dummies], axis=1)
            features = features.drop(columns=['segment_first']) 
        
        return features


class ChurnPredictor:
    """
    Production-ready churn prediction model.
    
    Supports multiple model types with automatic hyperparameter tuning
    and comprehensive evaluation metrics.
    
    Example:
        >>> predictor = ChurnPredictor()
        >>> predictor.fit(X_train, y_train)
        >>> predictions = predictor.predict_proba(X_test)
        >>> report = predictor.evaluate(X_test, y_test)
    """
    
    MODEL_REGISTRY = {
        'logistic_regression': LogisticRegression,
        'random_forest': RandomForestClassifier,
        'gradient_boosting': GradientBoostingClassifier
    }
    
    PARAM_GRIDS = {
        'logistic_regression': {
            'classifier__C': [0.01, 0.1, 1, 10],
            'classifier__penalty': ['l2']
        },
        'random_forest': {
            'classifier__n_estimators': [100, 200],
            'classifier__max_depth': [5, 10, None],
            'classifier__min_samples_split': [2, 5]
        },
        'gradient_boosting': {
            'classifier__n_estimators': [100, 200],
            'classifier__max_depth': [3, 5],
            'classifier__learning_rate': [0.05, 0.1]
        }
    }
    
    def __init__(self, config: Optional[ModelConfig] = None):
        self.config = config or ModelConfig()
        self.pipeline: Optional[Pipeline] = None
        self.best_params: Optional[Dict] = None
        self.feature_importances: Optional[pd.DataFrame] = None
        self.cv_scores: Optional[np.ndarray] = None
    
    def fit(
        self, 
        X: pd.DataFrame, 
        y: pd.Series,
        feature_names: Optional[List[str]] = None
    ) -> 'ChurnPredictor':
        """
        Train the churn prediction model.
        
        Args:
            X: Feature matrix
            y: Target variable (1 = churned, 0 = retained)
            feature_names: Optional list of feature names for importance tracking
        """
        logger.info(f"Training {self.config.model_type} model on {len(X)} samples")
        
        # Create pipeline
        model_class = self.MODEL_REGISTRY[self.config.model_type]
        
        self.pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', model_class(random_state=self.config.random_state))
        ])
        
        if self.config.tune_hyperparameters:
            # Grid search with cross-validation
            param_grid = self.PARAM_GRIDS[self.config.model_type]
            
            grid_search = GridSearchCV(
                self.pipeline,
                param_grid,
                cv=StratifiedKFold(
                    n_splits=self.config.cv_folds,
                    shuffle=True,
                    random_state=self.config.random_state
                ),
                scoring='roc_auc',
                n_jobs=self.config.n_jobs,
                verbose=0
            )
            
            grid_search.fit(X, y)
            
            self.pipeline = grid_search.best_estimator_
            self.best_params = grid_search.best_params_
            self.cv_scores = cross_val_score(
                self.pipeline, X, y, 
                cv=self.config.cv_folds, 
                scoring='roc_auc'
            )
            
            logger.info(f"Best params: {self.best_params}")
            logger.info(f"CV AUC: {self.cv_scores.mean():.3f} (+/- {self.cv_scores.std()*2:.3f})")
        else:
            self.pipeline.fit(X, y)
            self.cv_scores = cross_val_score(
                self.pipeline, X, y,
                cv=self.config.cv_folds,
                scoring='roc_auc'
            )
        
        # Extract feature importances
        self._compute_feature_importances(feature_names or X.columns.tolist())
        
        return self
    
    def _compute_feature_importances(self, feature_names: List[str]) -> None:
        """Extract and store feature importances."""
        classifier = self.pipeline.named_steps['classifier']
        
        if hasattr(classifier, 'feature_importances_'):
            importances = classifier.feature_importances_
        elif hasattr(classifier, 'coef_'):
            importances = np.abs(classifier.coef_[0])
        else:
            importances = np.zeros(len(feature_names))
        
        self.feature_importances = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False).reset_index(drop=True)
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict churn labels."""
        return self.pipeline.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict churn probabilities."""
        return self.pipeline.predict_proba(X)[:, 1]
    
    def evaluate(
        self, 
        X: pd.DataFrame, 
        y: pd.Series
    ) -> Dict[str, Any]:
        """
        Comprehensive model evaluation.
        
        Returns metrics and artifacts for model assessment.
        """
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)
        
        # ROC-AUC
        roc_auc = roc_auc_score(y, y_proba)
        
        # Precision-Recall
        precision, recall, thresholds = precision_recall_curve(y, y_proba)
        avg_precision = average_precision_score(y, y_proba)
        
        # Confusion matrix at default threshold
        cm = confusion_matrix(y, y_pred)
        
        # Classification report
        report = classification_report(y, y_pred, output_dict=True)
        
        # Find optimal threshold (F1)
        f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
        optimal_idx = np.argmax(f1_scores[:-1])  # Exclude last point
        optimal_threshold = thresholds[optimal_idx]
        
        results = {
            'roc_auc': roc_auc,
            'average_precision': avg_precision,
            'optimal_threshold': optimal_threshold,
            'optimal_f1': f1_scores[optimal_idx],
            'confusion_matrix': cm,
            'classification_report': report,
            'precision_curve': precision,
            'recall_curve': recall,
            'thresholds': thresholds,
            'cv_scores_mean': self.cv_scores.mean() if self.cv_scores is not None else None,
            'cv_scores_std': self.cv_scores.std() if self.cv_scores is not None else None
        }
        
        logger.info(f"Test ROC-AUC: {roc_auc:.3f}")
        logger.info(f"Test Avg Precision: {avg_precision:.3f}")
        logger.info(f"Optimal threshold: {optimal_threshold:.3f} (F1={f1_scores[optimal_idx]:.3f})")
        
        return results
    
    def get_top_features(self, n: int = 10) -> pd.DataFrame:
        """Get top N most important features."""
        if self.feature_importances is None:
            raise ValueError("Model not fitted yet")
        return self.feature_importances.head(n)


def train_churn_model(
    event_log: pd.DataFrame,
    model_type: str = "gradient_boosting",
    test_size: float = 0.2
) -> Tuple[ChurnPredictor, Dict[str, Any], pd.DataFrame]:
    """
    End-to-end churn model training.
    
    Convenience function that handles feature engineering, train/test split,
    model training, and evaluation.
    
    Args:
        event_log: Raw event log from player simulation
        model_type: Type of model to train
        test_size: Fraction of data for testing
    
    Returns:
        Tuple of (trained_model, evaluation_results, feature_importances)
    """
    logger.info("Starting end-to-end churn model training")
    
    # Feature engineering
    feature_engineer = ChurnFeatureEngineer()
    features = feature_engineer.fit_transform(event_log)
    
    # Prepare data
    feature_cols = feature_engineer.feature_names
    X = features[feature_cols]
    y = features['is_churned_last'].astype(int)
    
    logger.info(f"Features: {len(feature_cols)}, Samples: {len(X)}, Churn rate: {y.mean():.1%}")
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        stratify=y,
        random_state=42
    )
    
    # Train model
    config = ModelConfig(model_type=model_type)
    predictor = ChurnPredictor(config)
    predictor.fit(X_train, y_train, feature_cols)
    
    # Evaluate
    results = predictor.evaluate(X_test, y_test)
    
    return predictor, results, predictor.feature_importances


if __name__ == "__main__":
    # Demo with synthetic data
    from simulation.player_behavior import PlayerBehaviorModel
    
    print("=== Churn Prediction Pipeline Demo ===\n")
    
    # Generate data
    model = PlayerBehaviorModel(n_players=2000, seed=42)
    players = model.generate_players()
    events = model.simulate_period(players, n_days=21)
    
    print(f"Generated {len(events):,} events from {events['player_id'].nunique()} players")
    print(f"Churn rate: {events.groupby('player_id')['is_churned'].last().mean():.1%}\n")
    
    # Train model
    predictor, results, importances = train_churn_model(events)
    
    print("\n=== Model Performance ===")
    print(f"ROC-AUC: {results['roc_auc']:.3f}")
    print(f"Avg Precision: {results['average_precision']:.3f}")
    print(f"CV Score: {results['cv_scores_mean']:.3f} (+/- {results['cv_scores_std']*2:.3f})")
    
    print("\n=== Top Features ===")
    print(predictor.get_top_features(10).to_string(index=False))
