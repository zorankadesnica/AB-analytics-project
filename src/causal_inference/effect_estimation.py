"""
Causal Inference Module

Implements robust effect estimation methods:
- Bootstrap confidence intervals
- Permutation tests for exact p-values
- CUPED (Controlled-experiment Using Pre-Experiment Data)
- Regression adjustment for variance reduction
- Heterogeneous treatment effect analysis

Based on industry best practices from tech company experimentation platforms.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Callable
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from loguru import logger


@dataclass
class EffectEstimate:
    """Results from effect estimation."""
    metric_name: str
    control_mean: float
    treatment_mean: float
    absolute_effect: float
    relative_effect: float
    ci_lower: float
    ci_upper: float
    p_value: float
    standard_error: float
    sample_size_control: int
    sample_size_treatment: int
    method: str
    is_significant: bool


class EffectEstimator:
    """
    Robust causal effect estimation for A/B tests.
    
    Provides multiple methods for effect estimation and uncertainty
    quantification, allowing analysts to choose appropriate methods
    for their specific use case.
    
    Example:
        >>> estimator = EffectEstimator(alpha=0.05, n_bootstrap=10000)
        >>> effect = estimator.estimate_effect(
        ...     control_data, treatment_data, metric='spend'
        ... )
        >>> print(f"Effect: {effect.relative_effect:.1%} "
        ...       f"[{effect.ci_lower:.1%}, {effect.ci_upper:.1%}]")
    """
    
    def __init__(
        self,
        alpha: float = 0.05,
        n_bootstrap: int = 10000,
        n_permutations: int = 10000,
        seed: Optional[int] = None
    ):
        self.alpha = alpha
        self.n_bootstrap = n_bootstrap
        self.n_permutations = n_permutations
        self.rng = np.random.default_rng(seed)
    
    def estimate_effect(
        self,
        control: np.ndarray,
        treatment: np.ndarray,
        metric_name: str = "metric",
        method: str = "bootstrap"
    ) -> EffectEstimate:
        """
        Estimate treatment effect with confidence intervals.
        
        Args:
            control: Array of control group outcomes
            treatment: Array of treatment group outcomes
            metric_name: Name of the metric for reporting
            method: One of 'bootstrap', 'normal', 'permutation'
        
        Returns:
            EffectEstimate with point estimate and uncertainty
        """
        control = np.asarray(control)
        treatment = np.asarray(treatment)
        
        control_mean = np.mean(control)
        treatment_mean = np.mean(treatment)
        absolute_effect = treatment_mean - control_mean
        relative_effect = absolute_effect / control_mean if control_mean != 0 else np.inf
        
        if method == "bootstrap":
            ci_lower, ci_upper, se = self._bootstrap_ci(control, treatment)
            p_value = self._bootstrap_pvalue(control, treatment)
        elif method == "normal":
            ci_lower, ci_upper, se, p_value = self._normal_ci(control, treatment)
        elif method == "permutation":
            ci_lower, ci_upper, se = self._bootstrap_ci(control, treatment)
            p_value = self._permutation_pvalue(control, treatment)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return EffectEstimate(
            metric_name=metric_name,
            control_mean=control_mean,
            treatment_mean=treatment_mean,
            absolute_effect=absolute_effect,
            relative_effect=relative_effect,
            ci_lower=ci_lower / control_mean if control_mean != 0 else np.inf,
            ci_upper=ci_upper / control_mean if control_mean != 0 else np.inf,
            p_value=p_value,
            standard_error=se,
            sample_size_control=len(control),
            sample_size_treatment=len(treatment),
            method=method,
            is_significant=p_value < self.alpha
        )
    
    def _bootstrap_ci(
        self,
        control: np.ndarray,
        treatment: np.ndarray
    ) -> Tuple[float, float, float]:
        """
        Non-parametric bootstrap confidence interval.
        
        Uses percentile method for simplicity. BCa would be more accurate
        but adds complexity.
        """
        bootstrap_diffs = []
        
        for _ in range(self.n_bootstrap):
            # Resample with replacement
            control_sample = self.rng.choice(control, size=len(control), replace=True)
            treatment_sample = self.rng.choice(treatment, size=len(treatment), replace=True)
            
            diff = np.mean(treatment_sample) - np.mean(control_sample)
            bootstrap_diffs.append(diff)
        
        bootstrap_diffs = np.array(bootstrap_diffs)
        
        # Percentile confidence interval
        ci_lower = np.percentile(bootstrap_diffs, 100 * self.alpha / 2)
        ci_upper = np.percentile(bootstrap_diffs, 100 * (1 - self.alpha / 2))
        se = np.std(bootstrap_diffs)
        
        return ci_lower, ci_upper, se
    
    def _bootstrap_pvalue(
        self,
        control: np.ndarray,
        treatment: np.ndarray
    ) -> float:
        """
        Bootstrap p-value by shifting to null hypothesis.
        """
        observed_diff = np.mean(treatment) - np.mean(control)
        
        # Pool and center data
        pooled = np.concatenate([control, treatment])
        pooled_mean = np.mean(pooled)
        
        control_centered = control - np.mean(control) + pooled_mean
        treatment_centered = treatment - np.mean(treatment) + pooled_mean
        
        null_diffs = []
        for _ in range(self.n_bootstrap):
            control_sample = self.rng.choice(control_centered, size=len(control), replace=True)
            treatment_sample = self.rng.choice(treatment_centered, size=len(treatment), replace=True)
            null_diffs.append(np.mean(treatment_sample) - np.mean(control_sample))
        
        null_diffs = np.array(null_diffs)
        
        # Two-tailed p-value
        p_value = np.mean(np.abs(null_diffs) >= np.abs(observed_diff))
        
        return max(p_value, 1 / self.n_bootstrap)  # Avoid p=0
    
    def _permutation_pvalue(
        self,
        control: np.ndarray,
        treatment: np.ndarray
    ) -> float:
        """
        Exact permutation test p-value.
        
        Under the null hypothesis, group labels are exchangeable.
        """
        observed_diff = np.mean(treatment) - np.mean(control)
        pooled = np.concatenate([control, treatment])
        n_control = len(control)
        
        null_diffs = []
        for _ in range(self.n_permutations):
            self.rng.shuffle(pooled)
            perm_control = pooled[:n_control]
            perm_treatment = pooled[n_control:]
            null_diffs.append(np.mean(perm_treatment) - np.mean(perm_control))
        
        null_diffs = np.array(null_diffs)
        
        # Two-tailed p-value
        p_value = np.mean(np.abs(null_diffs) >= np.abs(observed_diff))
        
        return max(p_value, 1 / self.n_permutations)
    
    def _normal_ci(
        self,
        control: np.ndarray,
        treatment: np.ndarray
    ) -> Tuple[float, float, float, float]:
        """
        Normal approximation (Welch's t-test).
        """
        result = stats.ttest_ind(treatment, control, equal_var=False)
        
        # Manual calculation for CI
        diff = np.mean(treatment) - np.mean(control)
        se = np.sqrt(np.var(treatment) / len(treatment) + np.var(control) / len(control))
        
        # Degrees of freedom (Welch-Satterthwaite)
        s1, s2 = np.var(treatment), np.var(control)
        n1, n2 = len(treatment), len(control)
        df = (s1/n1 + s2/n2)**2 / ((s1/n1)**2/(n1-1) + (s2/n2)**2/(n2-1))
        
        t_crit = stats.t.ppf(1 - self.alpha / 2, df)
        
        ci_lower = diff - t_crit * se
        ci_upper = diff + t_crit * se
        
        return ci_lower, ci_upper, se, result.pvalue


class CUPEDEstimator:
    """
    CUPED: Controlled-experiment Using Pre-Experiment Data
    
    Uses pre-experiment data as a covariate to reduce variance in
    treatment effect estimation. Can reduce required sample size
    by 30-50% in practice.
    
    Reference: Deng et al. (2013) "Improving the Sensitivity of Online
    Controlled Experiments by Utilizing Pre-Experiment Data"
    
    Example:
        >>> cuped = CUPEDEstimator()
        >>> adjusted_control, adjusted_treatment = cuped.adjust(
        ...     pre_control, pre_treatment, post_control, post_treatment
        ... )
        >>> # Now use adjusted values for effect estimation
    """
    
    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)
        self.theta: Optional[float] = None
    
    def adjust(
        self,
        pre_control: np.ndarray,
        pre_treatment: np.ndarray,
        post_control: np.ndarray,
        post_treatment: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply CUPED adjustment.
        
        Y_adj = Y - theta * (X - E[X])
        
        where theta = Cov(Y, X) / Var(X) is estimated from pooled data.
        
        Args:
            pre_control: Pre-experiment outcomes for control
            pre_treatment: Pre-experiment outcomes for treatment
            post_control: Post-experiment outcomes for control
            post_treatment: Post-experiment outcomes for treatment
        
        Returns:
            Tuple of adjusted (control, treatment) arrays
        """
        # Ensure arrays match
        min_control = min(len(pre_control), len(post_control))
        min_treatment = min(len(pre_treatment), len(post_treatment))
        
        pre_control = pre_control[:min_control]
        post_control = post_control[:min_control]
        pre_treatment = pre_treatment[:min_treatment]
        post_treatment = post_treatment[:min_treatment]
        
        # Pool pre-experiment data for covariate
        X = np.concatenate([pre_control, pre_treatment])
        Y = np.concatenate([post_control, post_treatment])
        
        # Estimate theta using covariance method
        cov_XY = np.cov(X, Y)[0, 1]
        var_X = np.var(X)
        self.theta = cov_XY / var_X if var_X > 0 else 0
        
        # Calculate expected pre-experiment value
        E_X = np.mean(X)
        
        # Adjust post-experiment outcomes
        adj_control = post_control - self.theta * (pre_control - E_X)
        adj_treatment = post_treatment - self.theta * (pre_treatment - E_X)
        
        # Calculate variance reduction
        original_var = np.var(Y)
        adjusted_var = np.var(np.concatenate([adj_control, adj_treatment]))
        variance_reduction = 1 - adjusted_var / original_var
        
        logger.info(f"CUPED adjustment: theta={self.theta:.4f}, "
                   f"variance reduction={variance_reduction:.1%}")
        
        return adj_control, adj_treatment
    
    def estimate_variance_reduction(
        self,
        pre_data: np.ndarray,
        post_data: np.ndarray
    ) -> float:
        """
        Estimate expected variance reduction from CUPED.
        
        Useful for experiment planning to estimate sample size savings.
        
        Returns:
            Expected fraction of variance reduced (0 to 1)
        """
        # Variance reduction = rho^2 where rho is pre-post correlation
        correlation = np.corrcoef(pre_data[:len(post_data)], post_data)[0, 1]
        return correlation ** 2


class HeterogeneousTreatmentEffects:
    """
    Analyze heterogeneous treatment effects across segments.
    
    Important for understanding if treatment works differently
    for different player types (whales vs casual players, etc.)
    """
    
    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha
        self.estimator = EffectEstimator(alpha=alpha, n_bootstrap=5000)
    
    def analyze_by_segment(
        self,
        data: pd.DataFrame,
        outcome_col: str,
        group_col: str = "group",
        segment_col: str = "segment"
    ) -> pd.DataFrame:
        """
        Estimate treatment effects for each segment.
        
        Args:
            data: DataFrame with outcome, group, and segment columns
            outcome_col: Name of outcome variable
            group_col: Name of group assignment column
            segment_col: Name of segment column
        
        Returns:
            DataFrame with segment-level effect estimates
        """
        results = []
        
        segments = data[segment_col].unique()
        
        for segment in segments:
            segment_data = data[data[segment_col] == segment]
            
            control = segment_data[segment_data[group_col] == 'control'][outcome_col].values
            treatment = segment_data[segment_data[group_col] == 'treatment'][outcome_col].values
            
            if len(control) < 30 or len(treatment) < 30:
                logger.warning(f"Segment {segment} has insufficient data, skipping")
                continue
            
            effect = self.estimator.estimate_effect(
                control, treatment, 
                metric_name=f"{outcome_col}_{segment}"
            )
            
            results.append({
                'segment': segment,
                'n_control': effect.sample_size_control,
                'n_treatment': effect.sample_size_treatment,
                'control_mean': effect.control_mean,
                'treatment_mean': effect.treatment_mean,
                'relative_effect': effect.relative_effect,
                'ci_lower': effect.ci_lower,
                'ci_upper': effect.ci_upper,
                'p_value': effect.p_value,
                'is_significant': effect.is_significant
            })
        
        return pd.DataFrame(results)
    
    def interaction_test(
        self,
        data: pd.DataFrame,
        outcome_col: str,
        group_col: str = "group",
        segment_col: str = "segment"
    ) -> Dict[str, float]:
        """
        Test for significant interaction between treatment and segment.
        
        Uses regression with interaction terms to test if treatment
        effects differ significantly across segments.
        """
        # Create dummy variables
        df = data.copy()
        df['is_treatment'] = (df[group_col] == 'treatment').astype(int)
        
        # Get segment dummies (leaving one out as reference)
        segment_dummies = pd.get_dummies(df[segment_col], prefix='seg', drop_first=True)
        
        # Create interaction terms
        for col in segment_dummies.columns:
            df[f'interact_{col}'] = df['is_treatment'] * segment_dummies[col]
        
        # Run regression
        interaction_cols = [c for c in df.columns if c.startswith('interact_')]
        X_cols = ['is_treatment'] + list(segment_dummies.columns) + interaction_cols
        
        X = sm.add_constant(df[X_cols])
        y = df[outcome_col]
        
        model = sm.OLS(y, X).fit()
        
        # F-test for joint significance of interaction terms
        f_test = model.f_test([f'{c} = 0' for c in interaction_cols])
        
        return {
            'f_statistic': float(f_test.fvalue),
            'p_value': float(f_test.pvalue),
            'has_heterogeneity': float(f_test.pvalue) < self.alpha,
            'r_squared': model.rsquared,
            'n_observations': int(model.nobs)
        }


if __name__ == "__main__":
    # Demo
    np.random.seed(42)
    
    # Generate sample data
    control = np.random.normal(100, 15, 1000)
    treatment = np.random.normal(105, 15, 1000)  # 5% lift
    
    estimator = EffectEstimator(seed=42)
    
    print("=== Effect Estimation Demo ===\n")
    
    for method in ['bootstrap', 'normal', 'permutation']:
        effect = estimator.estimate_effect(control, treatment, "revenue", method=method)
        print(f"{method.upper()}:")
        print(f"  Effect: {effect.relative_effect:.1%} "
              f"[{effect.ci_lower:.1%}, {effect.ci_upper:.1%}]")
        print(f"  p-value: {effect.p_value:.4f}")
        print(f"  Significant: {effect.is_significant}\n")
    
    # CUPED demo
    print("=== CUPED Variance Reduction ===\n")
    
    # Correlated pre/post data
    pre = np.random.normal(100, 15, 1000)
    post = 0.7 * pre + 0.3 * np.random.normal(100, 15, 1000) + 5
    
    cuped = CUPEDEstimator()
    variance_reduction = cuped.estimate_variance_reduction(pre, post)
    print(f"Expected variance reduction: {variance_reduction:.1%}")
    print(f"Equivalent sample size multiplier: {1/(1-variance_reduction):.1f}x")
