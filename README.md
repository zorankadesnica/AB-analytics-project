# 🎮 Game Economy Simulator with A/B Testing & Player Behavior Modeling

A  data science portfolio project demonstrating end-to-end analytics capabilities for gaming players.

## 🎯 What This Project Demonstrates

| Skill Area | Implementation |
|------------|----------------|
| **Causal Inference & A/B Testing** | Proper experiment design, power analysis, bootstrapping, and effect estimation |
| **Player Behavior Modeling** | Probabilistic models of engagement, spending, and churn |
| **Game Simulations** | Monte Carlo simulation of virtual economy dynamics |
| **Machine Learning** | Churn prediction model with feature engineering |
| **Data Engineering** | Telemetry schema design, data transformations, quality checks |
| **Business Analytics** | Interactive dashboards, automated reporting, alerting system |
| **Production Code** | OOP design, type hints, logging, configuration management |

---

## 📁 Project Structure

```
game_analytics_project/
├── README.md
├── requirements.txt
├── config.yaml                    # Configuration management
├── src/
│   ├── __init__.py
│   ├── simulation/
│   │   ├── __init__.py
│   │   ├── player_behavior.py     # Probabilistic player models
│   │   ├── game_economy.py        # Virtual economy simulation
│   │   └── ab_test_simulator.py   # A/B test simulation engine
│   ├── causal_inference/
│   │   ├── __init__.py
│   │   ├── experiment_design.py   # Power analysis, sample sizing
│   │   └── effect_estimation.py   # Bootstrap CI, permutation tests
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── feature_engineering.py # Player behavior features
│   │   └── churn_model.py         # Production-ready ML pipeline
│   ├── telemetry/
│   │   ├── __init__.py
│   │   ├── schema.py              # Event schema definitions
│   │   └── data_quality.py        # Quality checks & validation
│   └── analytics/
│       ├── __init__.py
│       ├── dashboards.py          # Plotly dashboard components
│       └── alerts.py              # Automated monitoring
├── notebooks/
│   └── demo_analysis.ipynb        # Interactive demo
├── tests/
│   └── test_simulation.py
└── data/
    └── .gitkeep
```

---

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the simulation and analysis
python run_demo.py

# Launch interactive dashboard
python -m streamlit run dashboard.py
```

---

## 🔬 Key Components

### 1. Player Behavior Modeling (`src/simulation/player_behavior.py`)

Models real player behaviors using probability distributions:
- **Session duration**: Log-normal distribution with player-specific parameters
- **Spending propensity**: Beta-binomial model for conversion probability
- **Engagement decay**: Exponential decay with random retention events

### 2. A/B Test Simulation (`src/simulation/ab_test_simulator.py`)

Generates realistic experiment data:
- Pre-experiment power analysis
- Proper randomization with stratification
- Network effects and novelty bias simulation

### 3. Causal Inference (`src/causal_inference/`)

Robust effect estimation:
- **Bootstrap confidence intervals**: Non-parametric uncertainty quantification
- **Permutation tests**: Exact p-values without distributional assumptions
- **Regression adjustment**: Variance reduction via pre-treatment covariates

### 4. Churn Prediction ML Pipeline (`src/ml/`)

Production-ready model:
- Feature engineering for player lifecycle
- Cross-validated hyperparameter tuning
- Model interpretation with SHAP values

### 5. Telemetry & Data Quality (`src/telemetry/`)

Data engineering best practices:
- Event schema validation with Pydantic
- Anomaly detection for data quality
- Automated data freshness monitoring

---

## 📊 Sample Outputs

### A/B Test Analysis Dashboard
- Treatment vs Control distributions
- Effect size with confidence intervals
- Statistical power achieved
- Segment-level heterogeneity

### Player Behavior Insights
- Engagement funnel visualization
- Spending pattern clusters
- Churn risk scoring

---

## 🎓 Talking Points for Interview

1. **Why simulate instead of using real data?**
   - Demonstrates understanding of data generation process
   - Shows ability to model complex player behaviors
   - Enables testing of edge cases and rare events

2. **How did you validate your A/B test methodology?**
   - Type I error rate via permutation null distribution
   - Coverage of confidence intervals via simulation
   - Power curves under various effect sizes

3. **What would you add with more time?**
   - DoubleML for heterogeneous treatment effects
   - Real-time dashboard with streaming data
   - MLOps pipeline with model versioning

---

## 📚 Technologies Used

- **Python 3.10+**: Type hints, dataclasses, modern features
- **NumPy/Pandas**: Efficient data manipulation
- **SciPy/Statsmodels**: Statistical analysis
- **Scikit-learn**: Machine learning pipeline
- **Plotly/Streamlit**: Interactive visualizations
- **Pydantic**: Data validation
- **PyYAML**: Configuration management

---

## 👤 Author

[Your Name]  
Portfolio: [your-site.com]  
LinkedIn: [linkedin.com/in/yourprofile]
