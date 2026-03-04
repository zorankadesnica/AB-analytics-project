#!/usr/bin/env python3
"""
Game Analytics Project - Demo Script

This script demonstrates the full capabilities of the project:
1. Player behavior simulation
2. A/B test design and execution
3. Causal inference and effect estimation
4. Churn prediction ML pipeline
5. Dashboard visualizations

Run: python run_demo.py
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import numpy as np
import pandas as pd
from loguru import logger

# Configure logging
logger.remove()
logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss} | {level} | {message}")


def main():
    """Run complete demo of all project components."""
    
    print("=" * 60)
    print("🎮 GAME ANALYTICS PROJECT - FULL DEMO")
    print("=" * 60)
    
    # ========================================
    # 1. PLAYER BEHAVIOR SIMULATION
    # ========================================
    print("\n" + "=" * 60)
    print("📊 PART 1: Player Behavior Simulation")
    print("=" * 60)
    
    from simulation.player_behavior import PlayerBehaviorModel, calculate_player_features
    
    # Initialize model
    behavior_model = PlayerBehaviorModel(n_players=3000, seed=42)
    players = behavior_model.generate_players()
    
    # Simulate 21 days
    event_log = behavior_model.simulate_period(players, n_days=21)
    
    print(f"\n✅ Simulated {len(event_log):,} events")
    print(f"   - Players: {event_log['player_id'].nunique():,}")
    print(f"   - Days: {event_log['day'].max()}")
    print(f"   - Total Revenue: ${event_log['spend'].sum():,.2f}")
    print(f"   - Churn Rate: {event_log.groupby('player_id')['is_churned'].last().mean():.1%}")
    
    # Segment breakdown
    print("\n📈 Revenue by Segment:")
    segment_revenue = event_log.groupby('segment')['spend'].sum().sort_values(ascending=False)
    for segment, revenue in segment_revenue.items():
        pct = revenue / segment_revenue.sum() * 100
        print(f"   - {segment}: ${revenue:,.2f} ({pct:.1f}%)")
    
    # ========================================
    # 2. A/B TEST SIMULATION
    # ========================================
    print("\n" + "=" * 60)
    print("🧪 PART 2: A/B Test Simulation")
    print("=" * 60)
    
    from simulation.ab_test_simulator import ABTestSimulator, ExperimentConfig
    
    # Power analysis
    simulator = ABTestSimulator(n_players=5000, seed=42)
    power_result = simulator.power_analysis(
        baseline_rate=0.40,
        minimum_detectable_effect=0.05,
        power=0.8
    )
    
    print(f"\n📐 Power Analysis:")
    print(f"   - Baseline engagement: {power_result.baseline_rate:.0%}")
    print(f"   - Minimum detectable effect: {power_result.detectable_lift:.0%}")
    print(f"   - Required sample size: {power_result.required_sample_size:,}")
    
    # Run experiment
    config = ExperimentConfig(
        name="new_reward_system",
        treatment_effect={"engagement": 0.08, "spending": 0.12},
        pre_period_days=7,
        experiment_days=14,
        include_novelty_effect=True
    )
    
    experiment_results = simulator.run_experiment(config)
    
    exp_data = experiment_results['experiment']
    print(f"\n🔬 Experiment Results:")
    for group in ['control', 'treatment']:
        group_data = exp_data[exp_data['group'] == group]
        print(f"\n   {group.upper()}:")
        print(f"   - Engagement Rate: {group_data['is_active'].mean():.1%}")
        print(f"   - Avg Sessions: {group_data['sessions'].mean():.2f}")
        print(f"   - Total Revenue: ${group_data['spend'].sum():,.2f}")
    
    # Calculate lift
    control_engagement = exp_data[exp_data['group'] == 'control']['is_active'].mean()
    treatment_engagement = exp_data[exp_data['group'] == 'treatment']['is_active'].mean()
    lift = (treatment_engagement - control_engagement) / control_engagement * 100
    print(f"\n   📈 Engagement Lift: {lift:+.1f}%")
    
    # ========================================
    # 3. CAUSAL INFERENCE
    # ========================================
    print("\n" + "=" * 60)
    print("🔍 PART 3: Causal Inference & Effect Estimation")
    print("=" * 60)
    
    from causal_inference.effect_estimation import (
        EffectEstimator, CUPEDEstimator, HeterogeneousTreatmentEffects
    )
    
    # Effect estimation with bootstrap CI
    estimator = EffectEstimator(n_bootstrap=5000, seed=42)
    
    control_engagement = exp_data[exp_data['group'] == 'control']['is_active'].values
    treatment_engagement = exp_data[exp_data['group'] == 'treatment']['is_active'].values
    
    effect = estimator.estimate_effect(
        control_engagement,
        treatment_engagement,
        metric_name="engagement",
        method="bootstrap"
    )
    
    print(f"\n📊 Bootstrap Effect Estimation:")
    print(f"   - Control mean: {effect.control_mean:.3f}")
    print(f"   - Treatment mean: {effect.treatment_mean:.3f}")
    print(f"   - Relative effect: {effect.relative_effect:.1%}")
    print(f"   - 95% CI: [{effect.ci_lower:.1%}, {effect.ci_upper:.1%}]")
    print(f"   - p-value: {effect.p_value:.4f}")
    print(f"   - Significant: {'✅ Yes' if effect.is_significant else '❌ No'}")
    
    # CUPED variance reduction
    print(f"\n📉 CUPED Variance Reduction:")
    cuped = CUPEDEstimator(seed=42)
    
    # Use pre-period data
    pre_data = experiment_results['pre_period']
    pre_control = pre_data[pre_data['group'] == 'control'].groupby('player_id')['is_active'].mean().values
    pre_treatment = pre_data[pre_data['group'] == 'treatment'].groupby('player_id')['is_active'].mean().values
    post_control = exp_data[exp_data['group'] == 'control'].groupby('player_id')['is_active'].mean().values
    post_treatment = exp_data[exp_data['group'] == 'treatment'].groupby('player_id')['is_active'].mean().values
    
    # Match lengths
    min_len = min(len(pre_control), len(post_control), len(pre_treatment), len(post_treatment))
    
    adj_control, adj_treatment = cuped.adjust(
        pre_control[:min_len], pre_treatment[:min_len],
        post_control[:min_len], post_treatment[:min_len]
    )
    
    print(f"   - Theta (adjustment factor): {cuped.theta:.4f}")
    print(f"   - Original variance: {np.var(post_control):.4f}")
    print(f"   - Adjusted variance: {np.var(adj_control):.4f}")
    
    # Heterogeneous effects
    print(f"\n🎯 Heterogeneous Treatment Effects by Segment:")
    hte = HeterogeneousTreatmentEffects()
    segment_effects = hte.analyze_by_segment(exp_data, 'is_active')
    
    for _, row in segment_effects.iterrows():
        sig = "✅" if row['is_significant'] else "  "
        print(f"   {sig} {row['segment']}: {row['relative_effect']:+.1%} "
              f"[{row['ci_lower']:.1%}, {row['ci_upper']:.1%}]")
    
    # ========================================
    # 4. CHURN PREDICTION ML
    # ========================================
    print("\n" + "=" * 60)
    print("🤖 PART 4: Churn Prediction Machine Learning")
    print("=" * 60)
    
    from ml.churn_model import train_churn_model
    
    # Train model
    predictor, eval_results, feature_importances = train_churn_model(
        event_log,
        model_type="gradient_boosting",
        test_size=0.2
    )
    
    print(f"\n📈 Model Performance:")
    print(f"   - ROC-AUC: {eval_results['roc_auc']:.3f}")
    print(f"   - Avg Precision: {eval_results['average_precision']:.3f}")
    print(f"   - CV Score: {eval_results['cv_scores_mean']:.3f} "
          f"(+/- {eval_results['cv_scores_std']*2:.3f})")
    print(f"   - Optimal Threshold: {eval_results['optimal_threshold']:.3f}")
    print(f"   - F1 at Threshold: {eval_results['optimal_f1']:.3f}")
    
    print(f"\n🔑 Top 5 Predictive Features:")
    for _, row in predictor.get_top_features(5).iterrows():
        print(f"   - {row['feature']}: {row['importance']:.4f}")
    
    # ========================================
    # 5. DATA QUALITY
    # ========================================
    print("\n" + "=" * 60)
    print("✅ PART 5: Data Quality Checks")
    print("=" * 60)
    
    from telemetry.data_quality import DataQualityChecker
    
    checker = DataQualityChecker()
    quality_results = checker.run_all_checks(event_log)
    
    print(f"\n📋 Data Quality Results:")
    passed = sum(1 for r in quality_results if r.passed)
    print(f"   - Passed: {passed}/{len(quality_results)} checks")
    
    for result in quality_results:
        status = "✅" if result.passed else "❌"
        print(f"   {status} {result.check_name}: {result.metric_value:.4f} "
              f"(threshold: {result.threshold})")
    
    # ========================================
    # SUMMARY
    # ========================================
    print("\n" + "=" * 60)
    print("🎉 DEMO COMPLETE!")
    print("=" * 60)
    
    print("""
This project demonstrates:
✅ Probabilistic player behavior modeling
✅ A/B test design with power analysis
✅ Causal inference with bootstrap CIs
✅ CUPED for variance reduction
✅ Heterogeneous treatment effect analysis
✅ Production-ready ML churn prediction
✅ Automated data quality checks

Next steps:
- Run `streamlit run dashboard.py` for interactive dashboard
- Explore notebooks/demo_analysis.ipynb for deeper analysis
- Customize config.yaml for your use case
""")
    
    # Save sample data for dashboard
    output_dir = Path(__file__).parent / 'data'
    output_dir.mkdir(exist_ok=True)
    
    event_log.to_parquet(output_dir / 'event_log.parquet', index=False)
    experiment_results['experiment'].to_parquet(output_dir / 'experiment_data.parquet', index=False)
    
    print(f"💾 Sample data saved to {output_dir}/")
    
    return {
        'event_log': event_log,
        'experiment_results': experiment_results,
        'predictor': predictor,
        'eval_results': eval_results
    }


if __name__ == "__main__":
    results = main()
