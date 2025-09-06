# Smart Home Energy Management Environment

A custom OpenAI Gymnasium environment for reinforcement learning in smart home energy management scenarios.

## Overview

This environment simulates a household with:
- **Battery storage system** (configurable capacity and charge/discharge rates)
- **Variable electricity load** (realistic daily consumption patterns)
- **Solar generation** (optional, with realistic daily patterns)
- **Time-varying electricity prices** (peak/off-peak pricing)

The goal is to train an RL agent to minimize electricity costs while managing battery usage efficiently.

## Environment Details

### State Space (Observation)
The observation is a vector containing:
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

### Episode Structure
- **Length**: 24 steps (representing 24 hours)
- **Reset**: Generates new load, solar, and price profiles for each episode
- **Termination**: After 24 hours

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Or install manually:
```bash
pip install gymnasium numpy stable-baselines3 matplotlib torch
```

## Usage

### Basic Usage
```python
from smart_home_env import SmartHomeEnergyEnv

# Create environment
env = SmartHomeEnergyEnv(
    battery_capacity=10.0,    # kWh
    max_charge_rate=3.0,      # kW
    episode_length=24,        # hours
    include_solar=True,       # Enable solar generation
    render_mode="human"       # Optional rendering
)

# Reset environment
obs, info = env.reset()

# Take action
action = [0.5]  # Charge at 50% of max rate
obs, reward, terminated, truncated, info = env.step(action)
```

### Training with Stable-Baselines3
```python
from stable_baselines3 import PPO
from smart_home_env import SmartHomeEnergyEnv

# Create environment
env = SmartHomeEnergyEnv()

# Create and train PPO agent
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=10000)

# Save model
model.save("smart_home_ppo")

# Evaluate
obs, info = env.reset()
for step in range(24):
    action, _ = model.predict(obs)
    obs, reward, terminated, truncated, info = env.step(action)
```

## Configuration Options

- `battery_capacity`: Battery capacity in kWh (default: 10.0)
- `max_charge_rate`: Maximum charge/discharge rate in kW (default: 3.0)
- `episode_length`: Number of steps per episode (default: 24)
- `include_solar`: Whether to include solar generation (default: True)
- `render_mode`: Rendering mode ("human" or None)

## Running Examples

1. **Simple Demo**:
```bash
python demo.py
```

2. **Full Training and Evaluation**:
```bash
python test_smart_home.py
```

## Environment Validation

The environment is fully compatible with:
- ✅ OpenAI Gymnasium interface
- ✅ Stable-Baselines3
- ✅ Standard RL libraries

Test compatibility:
```python
from stable_baselines3.common.env_checker import check_env
from smart_home_env import SmartHomeEnergyEnv

env = SmartHomeEnergyEnv()
check_env(env)  # Should pass without errors
```

## Example Strategies

### Time-of-Use Strategy
```python
def time_based_action(hour):
    if 0 <= hour <= 6:      # Night (low prices)
        return [0.8]        # Charge
    elif 18 <= hour <= 23:  # Evening (high prices)
        return [-0.6]       # Discharge
    else:                   # Day (moderate prices)
        return [0.1]        # Slight charge during solar
```

### Solar-Following Strategy
```python
def solar_based_action(solar_generation, load):
    excess_solar = solar_generation - load
    if excess_solar > 0:
        return [0.8]        # Charge with excess solar
    elif excess_solar < -2:
        return [-0.4]       # Discharge if high load
    else:
        return [0.0]        # Idle
```

## Key Features

1. **Realistic Profiles**: Load, solar, and price patterns based on typical residential data
2. **Physical Constraints**: Battery capacity and charge/discharge limits enforced
3. **Flexible Configuration**: Adjustable parameters for different scenarios
4. **Stable-Baselines3 Ready**: Fully compatible with popular RL training libraries
5. **Comprehensive Testing**: Includes validation and example scripts

## Files

- `smart_home_env.py`: Main environment implementation
- `demo.py`: Simple demonstration script
- `test_smart_home.py`: Full training and evaluation example
- `requirements.txt`: Python dependencies
- `README.md`: This documentation

## Performance Tips

1. **Batch Training**: Use vectorized environments for faster training
2. **Hyperparameter Tuning**: Adjust learning rate and network architecture
3. **Reward Shaping**: Consider additional rewards for specific behaviors
4. **Episode Length**: Experiment with different episode lengths (daily, weekly)

## Future Enhancements

- Multiple households
- Electric vehicle charging
- Heat pump integration
- Grid frequency services
- Weather uncertainty
- Market participation
