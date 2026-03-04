"""
Player Behavior Modeling Module

Models player behaviors using probabilistic distributions derived from game theory
and empirical observations from the gaming industry.

Key Models:
- Session Duration: Log-normal distribution (multiplicative factors)
- Engagement: Beta-binomial model with decay
- Spending: Zero-inflated gamma distribution
- Churn: Survival model with engagement-dependent hazard
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import numpy as np
from scipy import stats
import pandas as pd
from loguru import logger


@dataclass
class PlayerSegment:
    """Defines behavioral parameters for a player segment."""
    name: str
    proportion: float
    engagement_mu: float  # Daily sessions
    engagement_sigma: float
    spending_propensity: float  # Probability of being a spender
    avg_spend: float
    churn_rate: float


# Pre-defined segments based on industry patterns
DEFAULT_SEGMENTS = [
    PlayerSegment("whale", 0.02, 5.0, 1.5, 0.95, 50.0, 0.005),
    PlayerSegment("dolphin", 0.08, 3.0, 1.0, 0.60, 15.0, 0.01),
    PlayerSegment("minnow", 0.20, 2.0, 0.8, 0.20, 5.0, 0.02),
    PlayerSegment("free_player", 0.70, 1.0, 0.5, 0.02, 2.0, 0.04),
]


@dataclass
class Player:
    """Individual player with behavioral attributes."""
    player_id: str
    segment: str
    
    # Engagement parameters (sampled from segment distribution)
    base_engagement_rate: float
    session_duration_mu: float
    session_duration_sigma: float
    
    # Spending parameters
    is_spender: bool
    spending_propensity: float
    avg_transaction_value: float
    
    # Churn parameters
    base_churn_rate: float
    days_since_install: int = 0
    is_churned: bool = False
    
    # State tracking
    total_sessions: int = 0
    total_spend: float = 0.0
    days_active: int = 0
    last_active_day: int = -1
    consecutive_inactive_days: int = 0


class PlayerBehaviorModel:
    """
    Probabilistic model of player behavior in a free-to-play game.
    
    Uses empirically-grounded distributions to simulate realistic:
    - Session patterns (when and how long players play)
    - Spending behavior (conversion and transaction values)
    - Churn dynamics (retention curves)
    
    Example:
        >>> model = PlayerBehaviorModel(n_players=1000, seed=42)
        >>> players = model.generate_players()
        >>> daily_data = model.simulate_day(players, day=1)
    """
    
    def __init__(
        self,
        n_players: int = 10000,
        segments: Optional[List[PlayerSegment]] = None,
        seed: Optional[int] = None
    ):
        self.n_players = n_players
        self.segments = segments or DEFAULT_SEGMENTS
        self.rng = np.random.default_rng(seed)
        
        # Validate segment proportions sum to 1
        total_prop = sum(s.proportion for s in self.segments)
        if not np.isclose(total_prop, 1.0):
            raise ValueError(f"Segment proportions must sum to 1, got {total_prop}")
        
        logger.info(f"Initialized PlayerBehaviorModel with {n_players} players")
    
    def generate_players(self) -> List[Player]:
        """Generate player population with segment-based attributes."""
        players = []
        
        for i in range(self.n_players):
            # Sample segment
            segment = self._sample_segment()
            
            # Sample individual parameters with heterogeneity
            player = Player(
                player_id=f"player_{i:06d}",
                segment=segment.name,
                base_engagement_rate=self._sample_engagement_rate(segment),
                session_duration_mu=np.log(segment.engagement_mu),
                session_duration_sigma=0.5 + self.rng.exponential(0.3),
                is_spender=self.rng.random() < segment.spending_propensity,
                spending_propensity=self.rng.beta(2, 5) if self.rng.random() < segment.spending_propensity else 0,
                avg_transaction_value=segment.avg_spend * self.rng.lognormal(0, 0.3),
                base_churn_rate=segment.churn_rate * self.rng.lognormal(0, 0.2),
            )
            players.append(player)
        
        logger.info(f"Generated {len(players)} players across {len(self.segments)} segments")
        return players
    
    def _sample_segment(self) -> PlayerSegment:
        """Sample a segment based on proportions."""
        probs = [s.proportion for s in self.segments]
        idx = self.rng.choice(len(self.segments), p=probs)
        return self.segments[idx]
    
    def _sample_engagement_rate(self, segment: PlayerSegment) -> float:
        """Sample individual engagement rate with heterogeneity."""
        # Beta distribution centered on segment mean
        alpha = segment.engagement_mu * 5
        beta = (1 - segment.engagement_mu) * 5 if segment.engagement_mu < 1 else 1
        return np.clip(self.rng.beta(max(alpha, 0.1), max(beta, 0.1)), 0.01, 0.99)
    
    def simulate_day(
        self,
        players: List[Player],
        day: int,
        treatment_effect: Optional[Dict[str, float]] = None
    ) -> pd.DataFrame:
        """
        Simulate one day of player activity.
        
        Args:
            players: List of Player objects
            day: Day number (1-indexed)
            treatment_effect: Optional dict with 'engagement' and 'spending' multipliers
        
        Returns:
            DataFrame with daily events per player
        """
        events = []
        
        for player in players:
            if player.is_churned:
                continue
            
            player.days_since_install = day
            
            # Apply treatment effects if provided
            engagement_mult = 1.0
            spending_mult = 1.0
            if treatment_effect:
                engagement_mult = 1 + treatment_effect.get('engagement', 0)
                spending_mult = 1 + treatment_effect.get('spending', 0)
            
            # Engagement decision (with decay over time)
            decay_factor = np.exp(-0.01 * day)  # Slight decay
            effective_engagement = player.base_engagement_rate * decay_factor * engagement_mult
            
            # Boost engagement if recently active (habit formation)
            if player.consecutive_inactive_days == 0 and player.last_active_day >= 0:
                effective_engagement *= 1.2
            
            is_active = self.rng.random() < effective_engagement
            
            if is_active:
                player.days_active += 1
                player.consecutive_inactive_days = 0
                player.last_active_day = day
                
                # Session count (Poisson)
                n_sessions = max(1, self.rng.poisson(2))
                
                daily_spend = 0.0
                total_session_time = 0.0
                
                for session in range(n_sessions):
                    # Session duration (log-normal)
                    session_duration = self.rng.lognormal(
                        player.session_duration_mu,
                        player.session_duration_sigma
                    )
                    total_session_time += session_duration
                    
                    # Spending decision (per session)
                    if player.is_spender and self.rng.random() < player.spending_propensity * spending_mult:
                        transaction = player.avg_transaction_value * self.rng.lognormal(0, 0.5)
                        daily_spend += transaction
                
                player.total_sessions += n_sessions
                player.total_spend += daily_spend
                
                events.append({
                    'player_id': player.player_id,
                    'day': day,
                    'segment': player.segment,
                    'is_active': True,
                    'sessions': n_sessions,
                    'session_time_minutes': round(total_session_time, 2),
                    'spend': round(daily_spend, 2),
                    'lifetime_spend': round(player.total_spend, 2),
                    'days_active': player.days_active,
                    'is_churned': False
                })
            else:
                player.consecutive_inactive_days += 1
                
                # Churn decision (higher probability with consecutive inactive days)
                churn_hazard = player.base_churn_rate * (1 + 0.1 * player.consecutive_inactive_days)
                if self.rng.random() < churn_hazard:
                    player.is_churned = True
                
                events.append({
                    'player_id': player.player_id,
                    'day': day,
                    'segment': player.segment,
                    'is_active': False,
                    'sessions': 0,
                    'session_time_minutes': 0,
                    'spend': 0,
                    'lifetime_spend': round(player.total_spend, 2),
                    'days_active': player.days_active,
                    'is_churned': player.is_churned
                })
        
        return pd.DataFrame(events)
    
    def simulate_period(
        self,
        players: List[Player],
        n_days: int,
        treatment_effect: Optional[Dict[str, float]] = None
    ) -> pd.DataFrame:
        """Simulate multiple days and return combined event log."""
        all_events = []
        
        for day in range(1, n_days + 1):
            daily_events = self.simulate_day(players, day, treatment_effect)
            all_events.append(daily_events)
            
            # Log progress
            active_count = len([p for p in players if not p.is_churned])
            if day % 7 == 0:
                logger.info(f"Day {day}: {active_count} active players remaining")
        
        return pd.concat(all_events, ignore_index=True)


def calculate_player_features(event_log: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer features from event log for ML modeling.
    
    Features capture:
    - Engagement patterns (frequency, recency, intensity)
    - Spending behavior (conversion, velocity, trajectory)
    - Lifecycle stage (tenure, activity decay)
    """
    features = event_log.groupby('player_id').agg({
        'day': ['min', 'max', 'count'],
        'sessions': ['sum', 'mean', 'std'],
        'session_time_minutes': ['sum', 'mean', 'max'],
        'spend': ['sum', 'mean', 'max', 'count'],
        'is_active': 'sum',
        'segment': 'first',
        'is_churned': 'last'
    })
    
    # Flatten column names
    features.columns = ['_'.join(col).strip() for col in features.columns.values]
    features = features.reset_index()
    
    # Derived features
    features['days_observed'] = features['day_max'] - features['day_min'] + 1
    features['activity_rate'] = features['is_active_sum'] / features['days_observed']
    features['spend_per_session'] = features['spend_sum'] / features['sessions_sum'].clip(1)
    features['is_spender'] = (features['spend_sum'] > 0).astype(int)
    features['sessions_per_active_day'] = features['sessions_sum'] / features['is_active_sum'].clip(1)
    
    # Trend features (comparing first vs second half)
    mid_day = event_log['day'].max() // 2
    
    first_half = event_log[event_log['day'] <= mid_day].groupby('player_id')['is_active'].sum()
    second_half = event_log[event_log['day'] > mid_day].groupby('player_id')['is_active'].sum()
    
    features['engagement_trend'] = (
        second_half.reindex(features['player_id']).fillna(0).values -
        first_half.reindex(features['player_id']).fillna(0).values
    )
    
    return features


if __name__ == "__main__":
    # Demo usage
    model = PlayerBehaviorModel(n_players=1000, seed=42)
    players = model.generate_players()
    
    # Simulate 14 days
    events = model.simulate_period(players, n_days=14)
    
    # Generate features
    features = calculate_player_features(events)
    
    print("\n=== Player Behavior Simulation Results ===")
    print(f"Total events: {len(events):,}")
    print(f"Unique players: {events['player_id'].nunique():,}")
    print(f"Total revenue: ${events['spend'].sum():,.2f}")
    print(f"Churn rate: {events.groupby('player_id')['is_churned'].last().mean():.1%}")
    print("\nFeature summary:")
    print(features.describe())
