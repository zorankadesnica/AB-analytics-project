"""
Dashboard & Visualization Module

Interactive dashboards for game analytics:
- A/B test results visualization
- Player behavior metrics
- Revenue and engagement KPIs
- Churn risk monitoring

Uses Plotly for interactive visualizations that can be embedded
in Streamlit, Dash, or exported as static reports.
"""

from typing import Dict, List, Optional, Any
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class ABTestDashboard:
    """
    Visualization components for A/B test analysis.
    
    Creates publication-ready charts for experiment reports.
    """
    
    @staticmethod
    def plot_metric_comparison(
        experiment_data: pd.DataFrame,
        metric: str,
        title: str = "A/B Test Results"
    ) -> go.Figure:
        """
        Compare metric distributions between control and treatment.
        
        Shows violin plots with box plots and statistical annotations.
        """
        fig = go.Figure()
        
        for group in ['control', 'treatment']:
            data = experiment_data[experiment_data['group'] == group][metric]
            
            fig.add_trace(go.Violin(
                y=data,
                name=group.capitalize(),
                box_visible=True,
                meanline_visible=True,
                fillcolor='lightblue' if group == 'control' else 'lightcoral',
                opacity=0.7
            ))
        
        # Add statistical annotation
        control_mean = experiment_data[experiment_data['group'] == 'control'][metric].mean()
        treatment_mean = experiment_data[experiment_data['group'] == 'treatment'][metric].mean()
        lift = (treatment_mean - control_mean) / control_mean * 100 if control_mean > 0 else 0
        
        fig.add_annotation(
            x=0.5, y=1.15,
            xref='paper', yref='paper',
            text=f"Lift: {lift:+.1f}%",
            showarrow=False,
            font=dict(size=16, color='darkgreen' if lift > 0 else 'darkred')
        )
        
        fig.update_layout(
            title=title,
            yaxis_title=metric.replace('_', ' ').title(),
            showlegend=True,
            template='plotly_white'
        )
        
        return fig
    
    @staticmethod
    def plot_daily_trends(
        daily_metrics: pd.DataFrame,
        metric: str,
        title: str = "Daily Metric Trends"
    ) -> go.Figure:
        """
        Plot daily metric trends for control vs treatment.
        """
        fig = go.Figure()
        
        colors = {'control': 'blue', 'treatment': 'red'}
        
        for group in ['control', 'treatment']:
            group_data = daily_metrics[daily_metrics['group'] == group]
            
            fig.add_trace(go.Scatter(
                x=group_data['day'],
                y=group_data[metric],
                mode='lines+markers',
                name=group.capitalize(),
                line=dict(color=colors[group], width=2),
                marker=dict(size=6)
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Day",
            yaxis_title=metric.replace('_', ' ').title(),
            template='plotly_white',
            hovermode='x unified'
        )
        
        return fig
    
    @staticmethod
    def plot_effect_forest(
        effects: List[Dict[str, Any]],
        title: str = "Treatment Effects by Segment"
    ) -> go.Figure:
        """
        Forest plot showing treatment effects across segments.
        
        Useful for heterogeneous treatment effect analysis.
        """
        fig = go.Figure()
        
        segments = [e['segment'] for e in effects]
        effects_vals = [e['relative_effect'] * 100 for e in effects]
        ci_lowers = [e['ci_lower'] * 100 for e in effects]
        ci_uppers = [e['ci_upper'] * 100 for e in effects]
        
        # Point estimates
        fig.add_trace(go.Scatter(
            x=effects_vals,
            y=segments,
            mode='markers',
            marker=dict(size=12, color='darkblue'),
            error_x=dict(
                type='data',
                symmetric=False,
                array=[u - e for u, e in zip(ci_uppers, effects_vals)],
                arrayminus=[e - l for e, l in zip(effects_vals, ci_lowers)],
                color='gray',
                thickness=2
            ),
            name='Effect'
        ))
        
        # Add zero line
        fig.add_vline(x=0, line_dash="dash", line_color="gray")
        
        fig.update_layout(
            title=title,
            xaxis_title="Treatment Effect (%)",
            yaxis_title="Segment",
            template='plotly_white',
            showlegend=False
        )
        
        return fig
    
    @staticmethod
    def plot_cumulative_effect(
        daily_data: pd.DataFrame,
        metric: str
    ) -> go.Figure:
        """
        Plot cumulative effect over time with confidence band.
        """
        # Calculate daily differences
        control_daily = daily_data[daily_data['group'] == 'control'].set_index('day')[metric]
        treatment_daily = daily_data[daily_data['group'] == 'treatment'].set_index('day')[metric]
        
        daily_diff = treatment_daily - control_daily
        cumulative = daily_diff.cumsum()
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=cumulative.index,
            y=cumulative.values,
            mode='lines+markers',
            fill='tozeroy',
            name='Cumulative Effect',
            line=dict(color='darkblue', width=2)
        ))
        
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        
        fig.update_layout(
            title=f"Cumulative Treatment Effect: {metric}",
            xaxis_title="Day",
            yaxis_title="Cumulative Difference",
            template='plotly_white'
        )
        
        return fig


class PlayerAnalyticsDashboard:
    """
    Visualization components for player behavior analytics.
    """
    
    @staticmethod
    def plot_retention_curve(
        event_log: pd.DataFrame,
        cohort_col: str = 'day_min'
    ) -> go.Figure:
        """
        Classic retention curve visualization.
        """
        # Calculate retention by day
        first_day = event_log.groupby('player_id')['day'].min()
        
        retention_data = []
        for day_offset in range(event_log['day'].max()):
            day_players = event_log[event_log['day'] == event_log['day'].min() + day_offset]['player_id'].unique()
            eligible = first_day[first_day <= event_log['day'].min()].index
            retained = len(set(day_players) & set(eligible))
            total = len(eligible)
            
            if total > 0:
                retention_data.append({
                    'day': day_offset,
                    'retention_rate': retained / total
                })
        
        df = pd.DataFrame(retention_data)
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=df['day'],
            y=df['retention_rate'] * 100,
            mode='lines+markers',
            fill='tozeroy',
            fillcolor='rgba(0,100,200,0.2)',
            line=dict(color='darkblue', width=2)
        ))
        
        fig.update_layout(
            title="Player Retention Curve",
            xaxis_title="Days Since Install",
            yaxis_title="Retention Rate (%)",
            template='plotly_white',
            yaxis_range=[0, 100]
        )
        
        return fig
    
    @staticmethod
    def plot_segment_distribution(
        event_log: pd.DataFrame
    ) -> go.Figure:
        """
        Player segment distribution with KPIs.
        """
        # Aggregate by segment
        segment_stats = event_log.groupby('segment').agg({
            'player_id': 'nunique',
            'spend': 'sum',
            'is_active': 'sum',
            'sessions': 'sum'
        }).reset_index()
        
        segment_stats.columns = ['segment', 'players', 'revenue', 'active_days', 'sessions']
        segment_stats['arpu'] = segment_stats['revenue'] / segment_stats['players']
        
        # Create subplots
        fig = make_subplots(
            rows=1, cols=2,
            specs=[[{'type': 'pie'}, {'type': 'bar'}]],
            subplot_titles=('Player Distribution', 'Revenue by Segment')
        )
        
        # Pie chart
        fig.add_trace(
            go.Pie(
                labels=segment_stats['segment'],
                values=segment_stats['players'],
                hole=0.4
            ),
            row=1, col=1
        )
        
        # Bar chart
        fig.add_trace(
            go.Bar(
                x=segment_stats['segment'],
                y=segment_stats['revenue'],
                marker_color='darkblue'
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title="Player Segments Overview",
            template='plotly_white',
            showlegend=False
        )
        
        return fig
    
    @staticmethod
    def plot_spending_distribution(
        event_log: pd.DataFrame
    ) -> go.Figure:
        """
        Spending distribution with whale identification.
        """
        player_spend = event_log.groupby('player_id')['spend'].sum().reset_index()
        
        # Categorize spenders
        player_spend['spender_type'] = pd.cut(
            player_spend['spend'],
            bins=[-1, 0, 10, 50, 200, float('inf')],
            labels=['Non-spender', 'Micro', 'Small', 'Medium', 'Whale']
        )
        
        fig = go.Figure()
        
        # Histogram of non-zero spenders
        spenders = player_spend[player_spend['spend'] > 0]
        
        fig.add_trace(go.Histogram(
            x=spenders['spend'],
            nbinsx=50,
            marker_color='darkblue',
            name='Distribution'
        ))
        
        # Add whale threshold line
        whale_threshold = 200
        fig.add_vline(
            x=whale_threshold, 
            line_dash="dash", 
            line_color="red",
            annotation_text="Whale threshold"
        )
        
        fig.update_layout(
            title="Player Spending Distribution (Spenders Only)",
            xaxis_title="Total Spend ($)",
            yaxis_title="Number of Players",
            template='plotly_white'
        )
        
        # Log scale for better visibility
        fig.update_xaxes(type="log")
        
        return fig
    
    @staticmethod
    def plot_churn_risk_scores(
        features: pd.DataFrame,
        risk_scores: np.ndarray
    ) -> go.Figure:
        """
        Churn risk score distribution and segment breakdown.
        """
        df = features.copy()
        df['churn_risk'] = risk_scores
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Risk Score Distribution', 'Risk by Segment')
        )
        
        # Histogram
        fig.add_trace(
            go.Histogram(
                x=df['churn_risk'],
                nbinsx=30,
                marker_color='darkred'
            ),
            row=1, col=1
        )
        
        # Box plot by segment
        if 'segment_first' in df.columns:
            for segment in df['segment_first'].unique():
                segment_data = df[df['segment_first'] == segment]['churn_risk']
                fig.add_trace(
                    go.Box(y=segment_data, name=segment),
                    row=1, col=2
                )
        
        fig.update_layout(
            title="Churn Risk Analysis",
            template='plotly_white',
            showlegend=False
        )
        
        return fig


class KPIDashboard:
    """
    Key Performance Indicator dashboard components.
    """
    
    @staticmethod
    def create_kpi_cards(metrics: Dict[str, float]) -> go.Figure:
        """
        Create KPI indicator cards.
        """
        fig = go.Figure()
        
        n_metrics = len(metrics)
        
        for i, (name, value) in enumerate(metrics.items()):
            fig.add_trace(go.Indicator(
                mode="number+delta",
                value=value,
                title={'text': name},
                domain={'row': 0, 'column': i},
                delta={'reference': value * 0.95}  # Show 5% comparison
            ))
        
        fig.update_layout(
            grid={'rows': 1, 'columns': n_metrics, 'pattern': "independent"},
            template='plotly_white',
            height=200
        )
        
        return fig
    
    @staticmethod
    def plot_revenue_trend(
        daily_data: pd.DataFrame,
        date_col: str = 'day',
        revenue_col: str = 'spend_sum'
    ) -> go.Figure:
        """
        Revenue trend with 7-day moving average.
        """
        df = daily_data.sort_values(date_col).copy()
        df['revenue_ma7'] = df[revenue_col].rolling(7, min_periods=1).mean()
        
        fig = go.Figure()
        
        # Daily revenue bars
        fig.add_trace(go.Bar(
            x=df[date_col],
            y=df[revenue_col],
            name='Daily Revenue',
            marker_color='lightblue',
            opacity=0.7
        ))
        
        # Moving average line
        fig.add_trace(go.Scatter(
            x=df[date_col],
            y=df['revenue_ma7'],
            mode='lines',
            name='7-day MA',
            line=dict(color='darkblue', width=3)
        ))
        
        fig.update_layout(
            title="Revenue Trend",
            xaxis_title="Day",
            yaxis_title="Revenue ($)",
            template='plotly_white',
            barmode='overlay'
        )
        
        return fig


def create_experiment_report(
    experiment_results: Dict[str, pd.DataFrame],
    output_path: Optional[str] = None
) -> Dict[str, go.Figure]:
    """
    Generate complete A/B test report with all visualizations.
    
    Args:
        experiment_results: Dict with 'experiment', 'daily_metrics', 'assignment' keys
        output_path: Optional path to save HTML report
    
    Returns:
        Dict of figures for each section
    """
    ab_dash = ABTestDashboard()
    player_dash = PlayerAnalyticsDashboard()
    
    figures = {}
    
    # Metric comparisons
    for metric in ['is_active', 'sessions', 'spend']:
        if metric in experiment_results['experiment'].columns:
            figures[f'comparison_{metric}'] = ab_dash.plot_metric_comparison(
                experiment_results['experiment'],
                metric,
                f"{metric.replace('_', ' ').title()} by Group"
            )
    
    # Daily trends
    daily = experiment_results.get('daily_metrics')
    if daily is not None and 'is_active_mean' in daily.columns:
        figures['daily_engagement'] = ab_dash.plot_daily_trends(
            daily, 'is_active_mean', 'Daily Engagement Rate'
        )
    
    # Cumulative effect
    if daily is not None and 'spend_sum' in daily.columns:
        figures['cumulative_revenue'] = ab_dash.plot_cumulative_effect(
            daily, 'spend_sum'
        )
    
    return figures


if __name__ == "__main__":
    # Demo with sample data
    print("=== Dashboard Demo ===\n")
    
    # Create sample data
    np.random.seed(42)
    n_samples = 1000
    
    sample_data = pd.DataFrame({
        'player_id': [f'p{i}' for i in range(n_samples)],
        'group': np.random.choice(['control', 'treatment'], n_samples),
        'segment': np.random.choice(['whale', 'dolphin', 'minnow', 'free'], n_samples, 
                                    p=[0.02, 0.08, 0.2, 0.7]),
        'day': np.random.randint(1, 15, n_samples),
        'is_active': np.random.binomial(1, 0.6, n_samples),
        'sessions': np.random.poisson(3, n_samples),
        'spend': np.random.exponential(5, n_samples) * np.random.binomial(1, 0.1, n_samples)
    })
    
    # Create dashboard components
    ab_dash = ABTestDashboard()
    
    fig = ab_dash.plot_metric_comparison(sample_data, 'sessions', 'Sessions by Group')
    print(f"Created metric comparison chart")
    
    # Save demo
    fig.write_html("/tmp/demo_chart.html")
    print(f"Saved demo to /tmp/demo_chart.html")
