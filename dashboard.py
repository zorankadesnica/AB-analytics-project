"""
Game Analytics Dashboard

Interactive Streamlit dashboard showcasing:
- Player behavior metrics
- A/B test results
- Churn risk analysis
- Real-time KPIs

Run: streamlit run dashboard.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page config
st.set_page_config(
    page_title="Game Analytics Dashboard",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
    }
    .big-number {
        font-size: 36px;
        font-weight: bold;
        color: #1f77b4;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_or_generate_data():
    """Load cached data or generate new simulation."""
    data_dir = Path(__file__).parent / 'data'
    
    # Try to load existing data
    if (data_dir / 'event_log.parquet').exists():
        event_log = pd.read_parquet(data_dir / 'event_log.parquet')
        experiment_data = pd.read_parquet(data_dir / 'experiment_data.parquet')
        return event_log, experiment_data, True
    
    # Generate new data
    from simulation.player_behavior import PlayerBehaviorModel
    from simulation.ab_test_simulator import ABTestSimulator, ExperimentConfig
    
    # Player simulation
    model = PlayerBehaviorModel(n_players=2000, seed=42)
    players = model.generate_players()
    event_log = model.simulate_period(players, n_days=21)
    
    # A/B test
    simulator = ABTestSimulator(n_players=3000, seed=42)
    config = ExperimentConfig(
        name="new_reward_system",
        treatment_effect={"engagement": 0.08, "spending": 0.12},
        pre_period_days=7,
        experiment_days=14
    )
    results = simulator.run_experiment(config)
    experiment_data = results['experiment']
    
    return event_log, experiment_data, False


def render_kpi_metrics(event_log: pd.DataFrame):
    """Render top-level KPI metrics."""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_players = event_log['player_id'].nunique()
        st.metric("Total Players", f"{total_players:,}")
    
    with col2:
        total_revenue = event_log['spend'].sum()
        st.metric("Total Revenue", f"${total_revenue:,.2f}")
    
    with col3:
        engagement_rate = event_log['is_active'].mean()
        st.metric("Engagement Rate", f"{engagement_rate:.1%}")
    
    with col4:
        churn_rate = event_log.groupby('player_id')['is_churned'].last().mean()
        st.metric("Churn Rate", f"{churn_rate:.1%}")


def render_retention_chart(event_log: pd.DataFrame):
    """Render retention curve."""
    max_day = event_log['day'].max()
    retention_data = []
    
    day_1_players = set(event_log[event_log['day'] == 1]['player_id'])
    
    for day in range(1, max_day + 1):
        day_players = set(event_log[
            (event_log['day'] == day) & (event_log['is_active'])
        ]['player_id'])
        
        retained = len(day_players & day_1_players)
        retention_data.append({
            'day': day,
            'retained_players': retained,
            'retention_rate': retained / len(day_1_players) if day_1_players else 0
        })
    
    df = pd.DataFrame(retention_data)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df['day'],
        y=df['retention_rate'] * 100,
        mode='lines+markers',
        fill='tozeroy',
        fillcolor='rgba(31, 119, 180, 0.2)',
        line=dict(color='#1f77b4', width=3),
        marker=dict(size=8)
    ))
    
    fig.update_layout(
        title="Player Retention Curve",
        xaxis_title="Days Since Install",
        yaxis_title="Retention Rate (%)",
        template='plotly_white',
        height=400,
        yaxis_range=[0, 100]
    )
    
    return fig


def render_segment_analysis(event_log: pd.DataFrame):
    """Render segment-level analysis."""
    segment_stats = event_log.groupby('segment').agg({
        'player_id': 'nunique',
        'spend': 'sum',
        'sessions': 'sum',
        'is_active': 'sum'
    }).reset_index()
    
    segment_stats.columns = ['Segment', 'Players', 'Revenue', 'Sessions', 'Active Days']
    segment_stats['ARPU'] = segment_stats['Revenue'] / segment_stats['Players']
    segment_stats['Sessions/Player'] = segment_stats['Sessions'] / segment_stats['Players']
    
    # Revenue pie chart
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{'type': 'pie'}, {'type': 'bar'}]],
        subplot_titles=('Revenue Share', 'ARPU by Segment')
    )
    
    fig.add_trace(
        go.Pie(
            labels=segment_stats['Segment'],
            values=segment_stats['Revenue'],
            hole=0.4,
            textinfo='label+percent'
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Bar(
            x=segment_stats['Segment'],
            y=segment_stats['ARPU'],
            marker_color=['#e74c3c', '#f39c12', '#3498db', '#95a5a6']
        ),
        row=1, col=2
    )
    
    fig.update_layout(
        height=400,
        showlegend=False,
        template='plotly_white'
    )
    
    return fig, segment_stats


def render_ab_test_results(experiment_data: pd.DataFrame):
    """Render A/B test comparison."""
    # Calculate metrics by group
    metrics = experiment_data.groupby('group').agg({
        'is_active': 'mean',
        'sessions': 'mean',
        'spend': ['sum', 'mean']
    }).round(4)
    
    metrics.columns = ['Engagement Rate', 'Avg Sessions', 'Total Revenue', 'Avg Spend']
    metrics = metrics.reset_index()
    
    # Violin plot for engagement
    fig = go.Figure()
    
    colors = {'control': '#3498db', 'treatment': '#e74c3c'}
    
    for group in ['control', 'treatment']:
        data = experiment_data[experiment_data['group'] == group]['sessions']
        fig.add_trace(go.Violin(
            y=data,
            name=group.capitalize(),
            box_visible=True,
            meanline_visible=True,
            fillcolor=colors[group],
            opacity=0.6,
            line_color='darkblue'
        ))
    
    # Calculate lift
    control_mean = experiment_data[experiment_data['group'] == 'control']['is_active'].mean()
    treatment_mean = experiment_data[experiment_data['group'] == 'treatment']['is_active'].mean()
    lift = (treatment_mean - control_mean) / control_mean * 100
    
    fig.add_annotation(
        x=0.5, y=1.12,
        xref='paper', yref='paper',
        text=f"Engagement Lift: {lift:+.1f}%",
        showarrow=False,
        font=dict(size=18, color='darkgreen' if lift > 0 else 'darkred')
    )
    
    fig.update_layout(
        title="A/B Test: Sessions Distribution",
        yaxis_title="Sessions per Day",
        template='plotly_white',
        height=400
    )
    
    return fig, metrics


def render_daily_trends(event_log: pd.DataFrame):
    """Render daily engagement and revenue trends."""
    daily = event_log.groupby('day').agg({
        'player_id': 'nunique',
        'is_active': 'sum',
        'spend': 'sum',
        'sessions': 'sum'
    }).reset_index()
    
    daily.columns = ['Day', 'DAU', 'Active Sessions', 'Revenue', 'Total Sessions']
    daily['Engagement'] = daily['Active Sessions'] / daily['DAU']
    
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Daily Active Users', 'Daily Revenue'),
        vertical_spacing=0.15
    )
    
    fig.add_trace(
        go.Scatter(
            x=daily['Day'],
            y=daily['DAU'],
            mode='lines+markers',
            name='DAU',
            line=dict(color='#3498db', width=2)
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Bar(
            x=daily['Day'],
            y=daily['Revenue'],
            name='Revenue',
            marker_color='#2ecc71'
        ),
        row=2, col=1
    )
    
    fig.update_layout(
        height=500,
        template='plotly_white',
        showlegend=False
    )
    
    return fig


def main():
    """Main dashboard application."""
    st.title("🎮 Game Analytics Dashboard")
    st.markdown("*Interactive dashboard for player behavior and A/B test analysis*")
    
    # Load data
    with st.spinner("Loading data..."):
        event_log, experiment_data, from_cache = load_or_generate_data()
    
    if from_cache:
        st.success("✅ Loaded cached data")
    else:
        st.info("📊 Generated fresh simulation data")
    
    # Sidebar
    st.sidebar.header("Dashboard Controls")
    
    view = st.sidebar.radio(
        "Select View",
        ["Overview", "A/B Test Analysis", "Player Segments", "Trends"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    ### About
    This dashboard demonstrates:
    - Player behavior modeling
    - A/B test visualization
    - Segment analysis
    - KPI monitoring
    """)
    
    # Main content
    if view == "Overview":
        st.header("📈 Key Metrics")
        render_kpi_metrics(event_log)
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Retention Curve")
            st.plotly_chart(render_retention_chart(event_log), use_container_width=True)
        
        with col2:
            st.subheader("Daily Trends")
            st.plotly_chart(render_daily_trends(event_log), use_container_width=True)
    
    elif view == "A/B Test Analysis":
        st.header("🧪 A/B Test Results")
        
        fig, metrics = render_ab_test_results(experiment_data)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Metrics Summary")
            st.dataframe(metrics.set_index('group').T.style.format("{:.4f}"))
            
            # Statistical test
            from scipy import stats
            control = experiment_data[experiment_data['group'] == 'control']['is_active']
            treatment = experiment_data[experiment_data['group'] == 'treatment']['is_active']
            t_stat, p_value = stats.ttest_ind(control, treatment)
            
            st.markdown("**Statistical Test**")
            st.markdown(f"- t-statistic: {t_stat:.3f}")
            st.markdown(f"- p-value: {p_value:.4f}")
            st.markdown(f"- Significant: {'✅ Yes' if p_value < 0.05 else '❌ No'}")
    
    elif view == "Player Segments":
        st.header("👥 Player Segments")
        
        fig, segment_stats = render_segment_analysis(event_log)
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Segment Details")
        st.dataframe(
            segment_stats.style.format({
                'Players': '{:,.0f}',
                'Revenue': '${:,.2f}',
                'Sessions': '{:,.0f}',
                'Active Days': '{:,.0f}',
                'ARPU': '${:.2f}',
                'Sessions/Player': '{:.1f}'
            })
        )
    
    elif view == "Trends":
        st.header("📊 Trend Analysis")
        
        st.plotly_chart(render_daily_trends(event_log), use_container_width=True)
        
        st.subheader("Engagement by Segment Over Time")
        
        daily_segment = event_log.groupby(['day', 'segment']).agg({
            'is_active': 'mean',
            'spend': 'sum'
        }).reset_index()
        
        fig = px.line(
            daily_segment,
            x='day',
            y='is_active',
            color='segment',
            title='Engagement Rate by Segment'
        )
        fig.update_layout(template='plotly_white', height=400)
        
        st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()
