"""
A/B Test Simulation Engine

Implements proper experimental design including:
- Pre-experiment power analysis
- Stratified randomization
- Novelty effect simulation
- Network effect handling

Based on best practices from tech company experimentation platforms.
"""

import copy
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from loguru import logger

from .player_behavior import PlayerBehaviorModel, Player, calculate_player_features


@dataclass
class ExperimentConfig:
    """Configuration for an A/B test experiment."""
    name: str
    treatment_effect: Dict[str, float]  # Expected effect sizes
    control_ratio: float = 0.5
    pre_period_days: int = 7
    experiment_days: int = 14
    stratify_by: Optional[str] = "segment"
    
    # Novelty effect parameters
    include_novelty_effect: bool = True
    novelty_decay_rate: float = 0.1  # How fast novelty wears off


@dataclass
class PowerAnalysisResult:
    """Results from power analysis."""
    required_sample_size: int
    effect_size: float
    power: float
    alpha: float
    baseline_rate: float
    detectable_lift: float


class ABTestSimulator:
    """
    Simulates A/B tests with realistic experimental conditions.
    
    Features:
    - Stratified randomization to balance covariates
    - Pre-period data for variance reduction (CUPED)
    - Novelty effect simulation
    - Network effects (optional)
    
    Example:
        >>> config = ExperimentConfig(
        ...     name="new_reward_system",
        ...     treatment_effect={"engagement": 0.08, "spending": 0.12}
        ... )
        >>> simulator = ABTestSimulator(n_players=5000, seed=42)
        >>> results = simulator.run_experiment(config)
    """
    
    def __init__(self, n_players: int = 10000, seed: Optional[int] = None):
        self.n_players = n_players
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.behavior_model = PlayerBehaviorModel(n_players, seed=seed)
        
        logger.info(f"Initialized ABTestSimulator with {n_players} players")
    
    @staticmethod
    def power_analysis(
        baseline_rate: float,
        minimum_detectable_effect: float,
        alpha: float = 0.05,
        power: float = 0.8
    ) -> PowerAnalysisResult:
        """
        Calculate required sample size for desired statistical power.
        
        Uses normal approximation for proportion comparison.
        
        Args:
            baseline_rate: Control group conversion/engagement rate
            minimum_detectable_effect: Relative lift to detect (e.g., 0.05 for 5%)
            alpha: Significance level (Type I error rate)
            power: Desired power (1 - Type II error rate)
        
        Returns:
            PowerAnalysisResult with sample size requirements
        """
        p1 = baseline_rate
        p2 = baseline_rate * (1 + minimum_detectable_effect)
        
        # Pooled standard error
        pooled_p = (p1 + p2) / 2
        pooled_se = np.sqrt(2 * pooled_p * (1 - pooled_p))
        
        # Effect size (Cohen's h for proportions)
        effect_size = 2 * (np.arcsin(np.sqrt(p2)) - np.arcsin(np.sqrt(p1)))
        
        # Z-scores for alpha and power
        z_alpha = stats.norm.ppf(1 - alpha / 2)
        z_beta = stats.norm.ppf(power)
        
        # Required sample size per group
        n_per_group = int(np.ceil(2 * ((z_alpha + z_beta) / effect_size) ** 2))
        
        result = PowerAnalysisResult(
            required_sample_size=n_per_group * 2,
            effect_size=effect_size,
            power=power,
            alpha=alpha,
            baseline_rate=baseline_rate,
            detectable_lift=minimum_detectable_effect
        )
        
        logger.info(f"Power analysis: need {result.required_sample_size:,} total users "
                   f"to detect {minimum_detectable_effect:.1%} lift with {power:.0%} power")
        
        return result
    
    def randomize(
        self,
        players: List[Player],
        control_ratio: float = 0.5,
        stratify_by: Optional[str] = "segment"
    ) -> Tuple[List[Player], List[Player]]:
        """
        Assign players to control/treatment with optional stratification.
        
        Stratification ensures balanced segment distribution across groups,
        reducing variance and improving experiment sensitivity.
        """
        if stratify_by is None:
            # Simple random assignment
            shuffled = players.copy()
            self.rng.shuffle(shuffled)
            split_idx = int(len(shuffled) * control_ratio)
            return shuffled[:split_idx], shuffled[split_idx:]
        
        # Stratified randomization
        control = []
        treatment = []
        
        # Group by stratification variable
        strata = {}
        for player in players:
            key = getattr(player, stratify_by)
            if key not in strata:
                strata[key] = []
            strata[key].append(player)
        
        # Randomize within each stratum
        for stratum_name, stratum_players in strata.items():
            shuffled = stratum_players.copy()
            self.rng.shuffle(shuffled)
            split_idx = int(len(shuffled) * control_ratio)
            control.extend(shuffled[:split_idx])
            treatment.extend(shuffled[split_idx:])
        
        logger.info(f"Randomized {len(players)} players: "
                   f"{len(control)} control, {len(treatment)} treatment")
        
        return control, treatment
    
    def _apply_novelty_effect(
        self,
        base_effect: float,
        day: int,
        decay_rate: float
    ) -> float:
        """
        Model novelty effect that inflates early treatment response.
        
        Many experiments show inflated effects early on that decay to
        true long-term effect over time.
        """
        # Exponential decay from 1.5x effect to 1x
        novelty_multiplier = 1 + 0.5 * np.exp(-decay_rate * day)
        return base_effect * novelty_multiplier
    
    def run_experiment(
        self,
        config: ExperimentConfig,
        players: Optional[List[Player]] = None
    ) -> Dict[str, pd.DataFrame]:
        """
        Run a complete A/B test experiment.
        
        Returns:
            Dict with keys:
            - 'pre_period': Pre-experiment data for both groups
            - 'experiment': Experiment period data
            - 'assignment': Group assignments
            - 'daily_metrics': Aggregated daily metrics by group
        """
        logger.info(f"Starting experiment: {config.name}")
        
        # Generate players if not provided
        if players is None:
            players = self.behavior_model.generate_players()
        
        # Randomize
        control_players, treatment_players = self.randomize(
            players,
            config.control_ratio,
            config.stratify_by
        )
        
        # Create deep copies to avoid contamination
        control_players = copy.deepcopy(control_players)
        treatment_players = copy.deepcopy(treatment_players)
        
        # Store assignments
        assignments = pd.DataFrame([
            {'player_id': p.player_id, 'group': 'control', 'segment': p.segment}
            for p in control_players
        ] + [
            {'player_id': p.player_id, 'group': 'treatment', 'segment': p.segment}
            for p in treatment_players
        ])
        
        results = {'assignment': assignments}
        
        # Pre-period (no treatment effects)
        logger.info(f"Simulating {config.pre_period_days} day pre-period...")
        pre_control = self.behavior_model.simulate_period(
            control_players, config.pre_period_days, treatment_effect=None
        )
        pre_control['group'] = 'control'
        pre_control['period'] = 'pre'
        
        pre_treatment = self.behavior_model.simulate_period(
            treatment_players, config.pre_period_days, treatment_effect=None
        )
        pre_treatment['group'] = 'treatment'
        pre_treatment['period'] = 'pre'
        
        results['pre_period'] = pd.concat([pre_control, pre_treatment], ignore_index=True)
        
        # Reset player states for experiment period
        for p in control_players + treatment_players:
            p.days_since_install = 0
            p.last_active_day = -1
            p.consecutive_inactive_days = 0
        
        # Experiment period
        logger.info(f"Simulating {config.experiment_days} day experiment period...")
        
        all_experiment_data = []
        
        for day in range(1, config.experiment_days + 1):
            # Control group - no treatment
            day_control = self.behavior_model.simulate_day(
                control_players, day, treatment_effect=None
            )
            day_control['group'] = 'control'
            day_control['period'] = 'experiment'
            
            # Treatment group - apply effects (with optional novelty)
            if config.include_novelty_effect:
                day_effect = {
                    k: self._apply_novelty_effect(v, day, config.novelty_decay_rate)
                    for k, v in config.treatment_effect.items()
                }
            else:
                day_effect = config.treatment_effect
            
            day_treatment = self.behavior_model.simulate_day(
                treatment_players, day, treatment_effect=day_effect
            )
            day_treatment['group'] = 'treatment'
            day_treatment['period'] = 'experiment'
            
            all_experiment_data.extend([day_control, day_treatment])
        
        results['experiment'] = pd.concat(all_experiment_data, ignore_index=True)
        
        # Calculate daily metrics
        results['daily_metrics'] = self._calculate_daily_metrics(results['experiment'])
        
        logger.info(f"Experiment {config.name} complete!")
        
        return results
    
    def _calculate_daily_metrics(self, experiment_data: pd.DataFrame) -> pd.DataFrame:
        """Aggregate daily metrics by group."""
        daily = experiment_data.groupby(['day', 'group']).agg({
            'player_id': 'count',
            'is_active': ['sum', 'mean'],
            'sessions': ['sum', 'mean'],
            'session_time_minutes': ['sum', 'mean'],
            'spend': ['sum', 'mean'],
            'is_churned': 'sum'
        }).reset_index()
        
        # Flatten columns
        daily.columns = [
            '_'.join(col).strip('_') if isinstance(col, tuple) else col 
            for col in daily.columns
        ]
        
        return daily


def run_aa_test(
    simulator: ABTestSimulator,
    n_iterations: int = 100,
    n_days: int = 14,
    alpha: float = 0.05
) -> Dict[str, float]:
    """
    Run A/A test to validate Type I error rate.
    
    A properly implemented experiment system should reject the null
    hypothesis at approximately the alpha rate when there is no effect.
    
    Returns:
        Dict with observed Type I error rate and other diagnostics
    """
    logger.info(f"Running A/A test with {n_iterations} iterations...")
    
    false_positives = 0
    p_values = []
    
    for i in range(n_iterations):
        # Run with zero effect
        config = ExperimentConfig(
            name=f"aa_test_{i}",
            treatment_effect={"engagement": 0, "spending": 0},
            experiment_days=n_days,
            include_novelty_effect=False
        )
        
        # Generate fresh players each iteration
        players = PlayerBehaviorModel(
            n_players=2000, 
            seed=simulator.seed + i if simulator.seed else None
        ).generate_players()
        
        results = simulator.run_experiment(config, players)
        
        # Test for difference in engagement rate
        exp_data = results['experiment']
        control = exp_data[exp_data['group'] == 'control']['is_active']
        treatment = exp_data[exp_data['group'] == 'treatment']['is_active']
        
        _, p_value = stats.ttest_ind(control, treatment)
        p_values.append(p_value)
        
        if p_value < alpha:
            false_positives += 1
    
    type_i_error_rate = false_positives / n_iterations
    
    result = {
        'type_i_error_rate': type_i_error_rate,
        'expected_rate': alpha,
        'n_iterations': n_iterations,
        'p_value_mean': np.mean(p_values),
        'p_value_std': np.std(p_values),
        'passed': abs(type_i_error_rate - alpha) < 0.02  # Within 2% of expected
    }
    
    logger.info(f"A/A test result: Type I error rate = {type_i_error_rate:.1%} "
               f"(expected {alpha:.1%})")
    
    return result


if __name__ == "__main__":
    # Demo: Run an A/B test
    simulator = ABTestSimulator(n_players=5000, seed=42)
    
    # Power analysis
    power_result = simulator.power_analysis(
        baseline_rate=0.4,
        minimum_detectable_effect=0.05,
        power=0.8
    )
    print(f"\nPower Analysis: Need {power_result.required_sample_size:,} users")
    
    # Run experiment
    config = ExperimentConfig(
        name="new_reward_system",
        treatment_effect={"engagement": 0.08, "spending": 0.12},
        pre_period_days=7,
        experiment_days=14
    )
    
    results = simulator.run_experiment(config)
    
    print("\n=== Experiment Results ===")
    print(f"Control players: {len(results['assignment'][results['assignment']['group'] == 'control'])}")
    print(f"Treatment players: {len(results['assignment'][results['assignment']['group'] == 'treatment'])}")
    
    exp = results['experiment']
    for group in ['control', 'treatment']:
        group_data = exp[exp['group'] == group]
        print(f"\n{group.upper()}:")
        print(f"  Engagement rate: {group_data['is_active'].mean():.1%}")
        print(f"  Avg spend: ${group_data['spend'].mean():.2f}")
        print(f"  Total revenue: ${group_data['spend'].sum():,.2f}")
