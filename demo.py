"""
Simple demo script for the Smart Home Energy Management Environment.
This script demonstrates basic usage without requiring all dependencies.
"""

from smart_home_env import SmartHomeEnergyEnv
import numpy as np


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
            action = np.array([0.8])  # Charge at 80% of max rate
        elif hour >= 18 and hour <= 23:  # Evening - high prices, discharge
            action = np.array([-0.6])  # Discharge at 60% of max rate
        else:  # Day - moderate prices, minimal action
            action = np.array([0.1])  # Small charge during solar hours
        
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        # Print detailed info every 3 hours
        if step % 3 == 0:
            current_load = env.load_profile[step]
            current_solar = env.solar_profile[step]
            current_price = env.price_profile[step]
            
            print(f"Hour {step:2d}: SOC={info['battery_soc']:.2f}, "
                  f"Load={current_load:.2f}kW, "
                  f"Solar={current_solar:.2f}kW, "
                  f"Price=${current_price:.3f}/kWh, "
                  f"Action={action[0]:+.2f}")
        
        if terminated or truncated:
            break
    
    print()
    print("Episode Summary:")
    print(f"Total Reward: {total_reward:.2f}")
    print(f"Total Cost: ${info['total_cost']:.2f}")
    print(f"Total Battery Usage: {info['total_battery_usage']:.2f} kWh")
    print(f"Final Battery SOC: {info['battery_soc']:.2f}")
    
    env.close()


def test_random_policy():
    """Test with random actions."""
    print("\n" + "=" * 50)
    print("Testing Random Policy")
    print("=" * 50)
    
    env = SmartHomeEnergyEnv()
    
    # Test multiple episodes
    episode_rewards = []
    episode_costs = []
    
    for episode in range(5):
        obs, info = env.reset(seed=100 + episode)
        total_reward = 0
        
        for step in range(24):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            
            if terminated or truncated:
                break
        
        episode_rewards.append(total_reward)
        episode_costs.append(info['total_cost'])
        
        print(f"Episode {episode + 1}: Reward={total_reward:.2f}, Cost=${info['total_cost']:.2f}")
    
    print(f"\nRandom Policy Results:")
    print(f"Average Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Average Cost: ${np.mean(episode_costs):.2f} ± ${np.std(episode_costs):.2f}")
    
    env.close()


def test_different_configurations():
    """Test environment with different configurations."""
    print("\n" + "=" * 50)
    print("Testing Different Configurations")
    print("=" * 50)
    
    configs = [
        {"battery_capacity": 5.0, "max_charge_rate": 2.0, "include_solar": False, "name": "Small Battery, No Solar"},
        {"battery_capacity": 15.0, "max_charge_rate": 5.0, "include_solar": True, "name": "Large Battery, With Solar"},
        {"battery_capacity": 10.0, "max_charge_rate": 1.0, "include_solar": True, "name": "Slow Charging"},
    ]
    
    for config in configs:
        name = config.pop("name")
        print(f"\nTesting: {name}")
        
        env = SmartHomeEnergyEnv(**config)
        obs, info = env.reset(seed=42)
        
        # Run a short test
        total_reward = 0
        for step in range(24):
            action = np.array([0.0])  # Idle action
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            
            if terminated or truncated:
                break
        
        print(f"  Observation space shape: {env.observation_space.shape}")
        print(f"  Idle policy reward: {total_reward:.2f}")
        print(f"  Idle policy cost: ${info['total_cost']:.2f}")
        
        env.close()


if __name__ == "__main__":
    simple_demo()
    test_random_policy()
    test_different_configurations()
