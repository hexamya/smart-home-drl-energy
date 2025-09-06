# Smart Home Energy Management with Deep Reinforcement Learning

A comprehensive deep reinforcement learning project for smart home energy management using PPO (Proximal Policy Optimization) agents trained on a custom OpenAI Gymnasium environment.

## 🏗️ Project Structure

```
drl/
├── src/                          # Source code
│   ├── environment/              # Environment implementation
│   │   └── smart_home_env.py    # SmartHomeEnergyEnv
│   ├── training/                 # Training scripts
│   │   └── train_ppo.py         # PPO training
│   ├── evaluation/               # Evaluation scripts
│   │   ├── comprehensive_evaluation.py
│   │   └── baseline_comparison.py
│   └── utils/                    # Utility functions
│       ├── config.py            # Configuration management
│       └── plotting.py          # Plotting utilities
├── examples/                     # Example scripts
│   ├── simple_demo.py           # Basic demonstration
│   └── minimal_test.py          # Environment testing
├── outputs/                      # Generated outputs
│   ├── models/                  # Trained models
│   ├── data/                    # CSV results
│   ├── images/                  # Plots and charts
│   └── logs/                    # Training logs
├── run.py                       # Main execution script
├── requirements.txt             # Dependencies
└── README.md                    # This file
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd drl

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Complete Pipeline

```bash
# Initialize, train, evaluate, and compare baselines
python run.py --full
```

### 3. Individual Components

```bash
# Setup project structure
python run.py --setup

# Train PPO agent
python run.py --train

# Run comprehensive evaluation
python run.py --evaluate

# Compare with baseline policies
python run.py --baseline

# Quick demonstration
python run.py --demo

# Clean outputs
python run.py --clean
```

## 🏠 Environment Details

### State Space (Observation)
- `battery_soc`: Battery state of charge (0.0 to 1.0)
- `current_load`: Household electricity demand (0.0 to 5.0 kW)
- `current_solar`: Solar generation (0.0 to 4.0 kW, if enabled)
- `current_price`: Electricity price (0.05 to 0.30 $/kWh)
- `sin_hour`, `cos_hour`: Cyclical time features (-1.0 to 1.0)

### Action Space
- **Continuous control**: Box space in [-1, 1]
- `-1.0`: Maximum battery discharge
- `0.0`: Battery idle
- `+1.0`: Maximum battery charge

### Reward Function
```python
reward = -(electricity_cost + battery_penalty)
```
where:
- `electricity_cost = max(0, grid_power) * current_price`
- `battery_penalty = 0.01 * abs(battery_power)` (simulates degradation)

## 🔧 Configuration

The project uses configuration files for easy customization:

```python
# Default configuration in src/utils/config.py
@dataclass
class EnvironmentConfig:
    battery_capacity: float = 10.0    # kWh
    max_charge_rate: float = 3.0      # kW
    episode_length: int = 24          # hours
    include_solar: bool = True
    render_mode: Optional[str] = None

@dataclass  
class TrainingConfig:
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    gamma: float = 0.99
    total_timesteps: int = 200000
    n_envs: int = 4
```

## 📊 Outputs

### Models
- `smart_home_ppo_final.zip`: Final trained PPO model
- `best_model/`: Best model during training (by evaluation callback)

### Data Files
- `detailed_evaluation_results.csv`: Step-by-step evaluation data
- `daily_summary_statistics.csv`: Daily aggregated statistics
- `baseline_comparison_results.csv`: Comparison with baseline policies

### Visualizations
- `sample_day_analysis.png`: Detailed time-series for a sample day
- `policy_comparison.png`: Performance comparison across policies
- `baseline_cost_comparison.png`: Cost comparison bar chart
- `rule_baseline_day_analysis.png`: Rule-based policy analysis

### Logs
- `tensorboard/`: TensorBoard logs for training monitoring
- `eval_logs/`: Evaluation callback logs

## 🎯 Baseline Policies

The project includes several baseline policies for comparison:

1. **PPO Agent**: Trained reinforcement learning agent
2. **Rule-Based**: Price-based charging/discharging strategy
3. **Time-Based**: Fixed schedule based on typical usage patterns
4. **No Battery**: No battery usage (grid-only)
5. **Random**: Random actions for comparison

## 📈 Results

The evaluation provides comprehensive metrics:

- **Daily Cost**: Total electricity cost per day
- **Reward**: RL agent reward (negative cost + penalties)
- **Battery Utilization**: State of charge patterns
- **Grid Power**: Import/export patterns
- **Policy Comparison**: Statistical comparison across policies

## 🔬 Advanced Usage

### Custom Training

```python
from src.training.train_ppo import train_ppo_agent
from src.utils.config import ProjectConfig

config = ProjectConfig()
config.training_config.total_timesteps = 500000
model_path = train_ppo_agent(output_dir="custom_outputs")
```

### Custom Evaluation

```python
from src.evaluation.comprehensive_evaluation import main as evaluate
from stable_baselines3 import PPO

# Load your model
model = PPO.load("path/to/your/model.zip")

# Run evaluation
evaluate(model_path="path/to/your/model.zip", output_dir="results")
```

### Environment Usage

```python
from src.environment.smart_home_env import SmartHomeEnergyEnv

# Create environment
env = SmartHomeEnergyEnv(
    battery_capacity=15.0,
    max_charge_rate=5.0,
    include_solar=True
)

# Use with any RL library
obs, info = env.reset()
action = env.action_space.sample()
obs, reward, terminated, truncated, info = env.step(action)
```

## 🛠️ Development

### Adding New Baseline Policies

1. Create policy class in `src/evaluation/baseline_comparison.py`
2. Implement `predict(obs, deterministic=True)` method
3. Add to evaluation loop in `main()` function

### Modifying Environment

1. Edit `src/environment/smart_home_env.py`
2. Update observation/action spaces if needed
3. Ensure compatibility with Gymnasium interface

### Custom Visualizations

1. Add plotting functions to `src/utils/plotting.py`
2. Use consistent styling with `setup_plot_style()`
3. Save outputs to appropriate directories

## 📋 Requirements

- Python 3.8+
- stable-baselines3
- gymnasium
- numpy
- pandas
- matplotlib
- seaborn

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- OpenAI Gymnasium for the RL environment interface
- Stable-Baselines3 for the PPO implementation
- The reinforcement learning community for best practices

## 📞 Support

For questions or issues:
1. Check the documentation in this README
2. Review the example scripts in `examples/`
3. Open an issue on GitHub

---

**Happy Learning!** 🚀
