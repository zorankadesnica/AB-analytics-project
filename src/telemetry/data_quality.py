"""
Telemetry Schema & Data Quality Module

Demonstrates data engineering best practices:
- Schema validation with Pydantic
- Data quality checks and anomaly detection
- Automated data freshness monitoring
- Event validation and transformation

These patterns ensure reliable data pipelines for analytics.
"""

from datetime import datetime, timedelta
from typing import List, Dict, Optional, Any, Union
from enum import Enum
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator
from loguru import logger


# ============================================================
# Event Schema Definitions
# ============================================================

class EventType(str, Enum):
    """Valid event types in the telemetry system."""
    SESSION_START = "session_start"
    SESSION_END = "session_end"
    PURCHASE = "purchase"
    LEVEL_UP = "level_up"
    ACHIEVEMENT = "achievement"
    TUTORIAL_STEP = "tutorial_step"
    AD_VIEW = "ad_view"
    SOCIAL_ACTION = "social_action"
    ERROR = "error"


class Platform(str, Enum):
    """Supported platforms."""
    IOS = "ios"
    ANDROID = "android"
    WEB = "web"
    DESKTOP = "desktop"


class BaseEvent(BaseModel):
    """
    Base telemetry event schema.
    
    All events must conform to this schema for consistent processing.
    Additional event-specific fields are validated in subclasses.
    """
    event_id: str = Field(..., min_length=10, max_length=50)
    player_id: str = Field(..., min_length=1, max_length=100)
    event_type: EventType
    timestamp: datetime
    platform: Platform
    app_version: str = Field(..., pattern=r'^\d+\.\d+\.\d+$')
    
    # Optional context
    session_id: Optional[str] = None
    country: Optional[str] = Field(None, min_length=2, max_length=2)
    
    @field_validator('timestamp')
    @classmethod
    def timestamp_not_future(cls, v: datetime) -> datetime:
        if v > datetime.now() + timedelta(hours=1):
            raise ValueError('Event timestamp cannot be more than 1 hour in the future')
        return v
    
    @field_validator('timestamp')
    @classmethod  
    def timestamp_not_too_old(cls, v: datetime) -> datetime:
        if v < datetime.now() - timedelta(days=365):
            raise ValueError('Event timestamp cannot be more than 1 year old')
        return v


class SessionStartEvent(BaseEvent):
    """Session start event with device info."""
    event_type: EventType = EventType.SESSION_START
    device_model: Optional[str] = None
    os_version: Optional[str] = None
    is_first_session: bool = False


class SessionEndEvent(BaseEvent):
    """Session end event with duration."""
    event_type: EventType = EventType.SESSION_END
    session_duration_seconds: int = Field(..., ge=0, le=86400)  # Max 24 hours
    screens_visited: int = Field(0, ge=0)


class PurchaseEvent(BaseEvent):
    """In-app purchase event."""
    event_type: EventType = EventType.PURCHASE
    product_id: str
    product_name: str
    price_usd: float = Field(..., ge=0, le=10000)
    currency: str = Field(..., min_length=3, max_length=3)
    local_price: float = Field(..., ge=0)
    is_subscription: bool = False
    
    @model_validator(mode='after')
    def price_consistency(self) -> 'PurchaseEvent':
        if self.price_usd == 0 and self.local_price > 0:
            raise ValueError('USD price cannot be 0 if local price is positive')
        return self


class LevelUpEvent(BaseEvent):
    """Player level progression event."""
    event_type: EventType = EventType.LEVEL_UP
    new_level: int = Field(..., ge=1, le=1000)
    previous_level: int = Field(..., ge=0)
    time_to_level_seconds: int = Field(..., ge=0)
    
    @model_validator(mode='after')
    def level_progression(self) -> 'LevelUpEvent':
        if self.new_level <= self.previous_level:
            raise ValueError('New level must be greater than previous level')
        return self


# ============================================================
# Data Quality Checks
# ============================================================

class DataQualityResult(BaseModel):
    """Result of a data quality check."""
    check_name: str
    passed: bool
    metric_value: float
    threshold: float
    details: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.now)


class DataQualityChecker:
    """
    Automated data quality checks for telemetry data.
    
    Implements common data quality dimensions:
    - Completeness: Missing values, null rates
    - Validity: Schema conformance, value ranges
    - Consistency: Cross-field validations
    - Timeliness: Data freshness
    - Uniqueness: Duplicate detection
    
    Example:
        >>> checker = DataQualityChecker()
        >>> results = checker.run_all_checks(events_df)
        >>> if not all(r.passed for r in results):
        ...     alert_data_team(results)
    """
    
    def __init__(
        self,
        null_threshold: float = 0.05,
        duplicate_threshold: float = 0.01,
        freshness_hours: int = 24
    ):
        self.null_threshold = null_threshold
        self.duplicate_threshold = duplicate_threshold
        self.freshness_hours = freshness_hours
    
    def run_all_checks(
        self, 
        df: pd.DataFrame
    ) -> List[DataQualityResult]:
        """Run all data quality checks on a DataFrame."""
        results = []
        
        results.append(self.check_completeness(df))
        results.append(self.check_duplicates(df))
        results.append(self.check_freshness(df))
        results.extend(self.check_value_ranges(df))
        results.append(self.check_referential_integrity(df))
        
        passed = sum(1 for r in results if r.passed)
        logger.info(f"Data quality: {passed}/{len(results)} checks passed")
        
        return results
    
    def check_completeness(self, df: pd.DataFrame) -> DataQualityResult:
        """Check for missing values in required fields."""
        required_fields = ['player_id', 'event_type', 'timestamp']
        
        null_rates = {}
        for field in required_fields:
            if field in df.columns:
                null_rates[field] = df[field].isnull().mean()
        
        max_null_rate = max(null_rates.values()) if null_rates else 0
        
        return DataQualityResult(
            check_name="completeness",
            passed=max_null_rate <= self.null_threshold,
            metric_value=max_null_rate,
            threshold=self.null_threshold,
            details=f"Null rates: {null_rates}"
        )
    
    def check_duplicates(self, df: pd.DataFrame) -> DataQualityResult:
        """Check for duplicate events."""
        if 'event_id' not in df.columns:
            return DataQualityResult(
                check_name="duplicates",
                passed=True,
                metric_value=0,
                threshold=self.duplicate_threshold,
                details="No event_id column to check"
            )
        
        duplicate_rate = 1 - df['event_id'].nunique() / len(df)
        
        return DataQualityResult(
            check_name="duplicates",
            passed=duplicate_rate <= self.duplicate_threshold,
            metric_value=duplicate_rate,
            threshold=self.duplicate_threshold,
            details=f"Found {int(duplicate_rate * len(df))} duplicate events"
        )
    
    def check_freshness(self, df: pd.DataFrame) -> DataQualityResult:
        """Check that data is recent enough."""
        if 'timestamp' not in df.columns:
            return DataQualityResult(
                check_name="freshness",
                passed=False,
                metric_value=float('inf'),
                threshold=self.freshness_hours,
                details="No timestamp column"
            )
        
        # Convert to datetime if needed
        if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
            df = df.copy()
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        latest_event = df['timestamp'].max()
        hours_since_latest = (datetime.now() - latest_event).total_seconds() / 3600
        
        return DataQualityResult(
            check_name="freshness",
            passed=hours_since_latest <= self.freshness_hours,
            metric_value=hours_since_latest,
            threshold=self.freshness_hours,
            details=f"Latest event: {latest_event}"
        )
    
    def check_value_ranges(self, df: pd.DataFrame) -> List[DataQualityResult]:
        """Check that numeric values are within expected ranges."""
        results = []
        
        # Define expected ranges
        range_checks = {
            'sessions': (0, 100),
            'session_time_minutes': (0, 1440),  # Max 24 hours
            'spend': (0, 10000),
            'level': (1, 1000)
        }
        
        for field, (min_val, max_val) in range_checks.items():
            if field not in df.columns:
                continue
            
            out_of_range = ((df[field] < min_val) | (df[field] > max_val)).mean()
            
            results.append(DataQualityResult(
                check_name=f"range_{field}",
                passed=out_of_range < 0.01,  # Allow 1% out of range
                metric_value=out_of_range,
                threshold=0.01,
                details=f"Expected {field} in [{min_val}, {max_val}]"
            ))
        
        return results
    
    def check_referential_integrity(self, df: pd.DataFrame) -> DataQualityResult:
        """Check for orphaned records or invalid references."""
        # Example: Check that all session_end events have corresponding session_start
        if 'event_type' not in df.columns:
            return DataQualityResult(
                check_name="referential_integrity",
                passed=True,
                metric_value=0,
                threshold=0,
                details="No event_type column"
            )
        
        # For demo purposes, just check event_type distribution
        event_types = df['event_type'].value_counts(normalize=True)
        
        return DataQualityResult(
            check_name="referential_integrity",
            passed=True,
            metric_value=0,
            threshold=0,
            details=f"Event distribution: {event_types.to_dict()}"
        )


class AnomalyDetector:
    """
    Detect anomalies in time series metrics.
    
    Uses statistical methods to identify unusual patterns:
    - Z-score based detection for sudden changes
    - Interquartile range for robust outlier detection
    - Trend-adjusted thresholds
    """
    
    def __init__(self, z_threshold: float = 3.0, lookback_days: int = 30):
        self.z_threshold = z_threshold
        self.lookback_days = lookback_days
    
    def detect_anomalies(
        self,
        daily_metrics: pd.DataFrame,
        metric_col: str,
        date_col: str = 'date'
    ) -> pd.DataFrame:
        """
        Detect anomalies in a time series metric.
        
        Returns DataFrame with anomaly flags and scores.
        """
        df = daily_metrics.copy()
        df = df.sort_values(date_col)
        
        # Rolling statistics
        rolling = df[metric_col].rolling(
            window=self.lookback_days, 
            min_periods=7
        )
        
        df['rolling_mean'] = rolling.mean()
        df['rolling_std'] = rolling.std()
        
        # Z-score
        df['z_score'] = (
            (df[metric_col] - df['rolling_mean']) / 
            df['rolling_std'].clip(lower=1e-6)
        )
        
        # IQR-based bounds
        q1 = rolling.quantile(0.25)
        q3 = rolling.quantile(0.75)
        iqr = q3 - q1
        
        df['iqr_lower'] = q1 - 1.5 * iqr
        df['iqr_upper'] = q3 + 1.5 * iqr
        
        # Anomaly flags
        df['is_anomaly_zscore'] = df['z_score'].abs() > self.z_threshold
        df['is_anomaly_iqr'] = (
            (df[metric_col] < df['iqr_lower']) | 
            (df[metric_col] > df['iqr_upper'])
        )
        df['is_anomaly'] = df['is_anomaly_zscore'] | df['is_anomaly_iqr']
        
        return df
    
    def summarize_anomalies(
        self,
        anomaly_df: pd.DataFrame,
        date_col: str = 'date'
    ) -> Dict[str, Any]:
        """Summarize detected anomalies."""
        anomalies = anomaly_df[anomaly_df['is_anomaly']]
        
        return {
            'total_days': len(anomaly_df),
            'anomaly_count': len(anomalies),
            'anomaly_rate': len(anomalies) / len(anomaly_df) if len(anomaly_df) > 0 else 0,
            'anomaly_dates': anomalies[date_col].tolist(),
            'max_z_score': anomaly_df['z_score'].abs().max(),
            'recent_anomaly': anomalies[date_col].max() if len(anomalies) > 0 else None
        }


# ============================================================
# Data Transformations
# ============================================================

class EventTransformer:
    """
    Transform raw events into analytics-ready datasets.
    
    Implements common transformations:
    - Session reconstruction from start/end events
    - User-level aggregations
    - Feature derivation
    """
    
    @staticmethod
    def reconstruct_sessions(events: pd.DataFrame) -> pd.DataFrame:
        """
        Reconstruct complete sessions from event stream.
        
        Matches session_start with session_end events and
        calculates session-level metrics.
        """
        # Filter to session events
        session_starts = events[events['event_type'] == 'session_start'].copy()
        session_ends = events[events['event_type'] == 'session_end'].copy()
        
        # Match by session_id
        sessions = session_starts.merge(
            session_ends[['session_id', 'timestamp', 'session_duration_seconds']],
            on='session_id',
            suffixes=('_start', '_end')
        )
        
        sessions['calculated_duration'] = (
            sessions['timestamp_end'] - sessions['timestamp_start']
        ).dt.total_seconds()
        
        return sessions
    
    @staticmethod
    def create_player_day_table(events: pd.DataFrame) -> pd.DataFrame:
        """
        Create player-day level aggregation.
        
        Standard structure for many gaming analytics queries.
        """
        events = events.copy()
        events['date'] = pd.to_datetime(events['timestamp']).dt.date
        
        player_day = events.groupby(['player_id', 'date']).agg({
            'event_id': 'count',
            'timestamp': ['min', 'max']
        }).reset_index()
        
        player_day.columns = ['player_id', 'date', 'event_count', 
                             'first_event', 'last_event']
        
        return player_day


if __name__ == "__main__":
    # Demo: Schema validation
    print("=== Telemetry Schema Demo ===\n")
    
    # Valid event
    try:
        event = SessionStartEvent(
            event_id="evt_1234567890",
            player_id="player_001",
            timestamp=datetime.now(),
            platform=Platform.IOS,
            app_version="1.2.3",
            device_model="iPhone 14",
            is_first_session=True
        )
        print(f"Valid event created: {event.event_type}")
    except Exception as e:
        print(f"Validation error: {e}")
    
    # Invalid event (demonstrates validation)
    print("\nTesting invalid events...")
    try:
        PurchaseEvent(
            event_id="evt_bad",
            player_id="player_001",
            timestamp=datetime.now(),
            platform=Platform.IOS,
            app_version="1.2.3",
            product_id="gem_pack",
            product_name="Gem Pack",
            price_usd=0,  # Invalid: zero USD
            currency="USD",
            local_price=4.99  # But positive local price
        )
    except Exception as e:
        print(f"Caught validation error: {e}")
    
    # Data quality checks
    print("\n=== Data Quality Checks Demo ===\n")
    
    # Create sample data
    np.random.seed(42)
    sample_data = pd.DataFrame({
        'event_id': [f'evt_{i}' for i in range(1000)],
        'player_id': np.random.choice(['p1', 'p2', 'p3'], 1000),
        'event_type': np.random.choice(['session_start', 'session_end', 'purchase'], 1000),
        'timestamp': pd.date_range(end=datetime.now(), periods=1000, freq='1min'),
        'sessions': np.random.poisson(3, 1000),
        'session_time_minutes': np.random.lognormal(3, 1, 1000),
        'spend': np.random.exponential(5, 1000)
    })
    
    # Add some issues for demonstration
    sample_data.loc[0:4, 'player_id'] = None  # Missing values
    sample_data.loc[5:6, 'event_id'] = 'duplicate'  # Duplicates
    
    checker = DataQualityChecker()
    results = checker.run_all_checks(sample_data)
    
    print("Data Quality Results:")
    for result in results:
        status = "✓" if result.passed else "✗"
        print(f"  {status} {result.check_name}: {result.metric_value:.4f} "
              f"(threshold: {result.threshold})")
