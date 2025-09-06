"""
Simple demo script for the Smart Home Energy Management Environment.
This script demonstrates basic usage without requiring all dependencies.
"""

import numpy as np
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from environment.smart_home_env import SmartHomeEnergyEnv


def simple_demo():
    """Run a simple demo of the environment."""
    print("Smart Home Energy Management Environment Demo")
    print("=" * 50)
    
    # Create environment
    env = SmartHomeEnergyEnv(
        battery_capacity=10.0,
        max_charge_rate=3.0,
        episode_length=24,
        include_solar=True,
        render_mode="human"
    )
    
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    print()
    
    # Run a simple episode with a basic strategy
    obs, info = env.reset(seed=42)
    total_reward = 0
    
    print("Running episode with simple strategy:")
    print("- Charge battery during low price hours (0-6)")
    print("- Discharge during high price hours (18-23)")
    print("- Idle during moderate price hours")
    print()
    
    for step in range(24):
        hour = step
        
        # Simple time-based strategy
        if hour >= 0 and hour <= 6:  # Night - low prices, charge
            action = [0.8]
        elif hour >= 18 and hour <= 23:  # Evening - high prices, discharge
            action = [-0.8]
        else:  # Day - moderate prices, idle
            action = [0.0]
        
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        env.render()
        
        if terminated or truncated:
            break
    
    print(f"\nEpisode finished!")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Total cost: ${info['total_cost']:.2f}")
    env.close()


def test_random_policy():
    """Test with random actions."""
    print("\n" + "=" * 50)
    print("Testing Random Policy")
    print("=" * 50)
    
    env = SmartHomeEnergyEnv()
    obs, info = env.reset(seed=123)
    total_reward = 0
    
    for step in range(24):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        if step % 6 == 0:  # Print every 6 hours
            print(f"Hour {step}: Action={action[0]:.2f}, Reward={reward:.3f}, SOC={info['battery_soc']:.2f}")
        
        if terminated or truncated:
            break
    
    print(f"\nRandom policy results:")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Total cost: ${info['total_cost']:.2f}")
    env.close()


def test_different_configurations():
    """Test environment with different configurations."""
    print("\n" + "=" * 50)
    print("Testing Different Configurations")
    print("=" * 50)
    
    configs = [
        {"battery_capacity": 5.0, "max_charge_rate": 2.0, "include_solar": False},
        {"battery_capacity": 15.0, "max_charge_rate": 5.0, "include_solar": True},
        {"battery_capacity": 10.0, "max_charge_rate": 1.0, "include_solar": True}
    ]
    
    for i, config in enumerate(configs):
        print(f"\nConfiguration {i+1}:")
        print(f"  Battery capacity: {config['battery_capacity']} kWh")
        print(f"  Max charge rate: {config['max_charge_rate']} kW")
        print(f"  Include solar: {config['include_solar']}")
        
        env = SmartHomeEnergyEnv(**config)
        obs, info = env.reset(seed=42)
        
        # Simple charging strategy
        total_reward = 0
        for step in range(24):
            action = [0.5]  # Always charge at 50%
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            
            if terminated or truncated:
                break
        
        print(f"  Total cost: ${info['total_cost']:.2f}")
        print(f"  Total reward: {total_reward:.2f}")
        env.close()


if __name__ == "__main__":
    simple_demo()
    test_random_policy()
    test_different_configurations()
