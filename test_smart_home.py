"""
Test script for the Smart Home Energy Management Environment.
This script demonstrates how to use the environment with Stable-Baselines3.
"""

import numpy as np
from smart_home_env import SmartHomeEnergyEnv
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
import matplotlib.pyplot as plt


def test_environment():
    """Test the basic functionality of the environment."""
    print("=" * 50)
    print("Testing Smart Home Energy Environment")
    print("=" * 50)
    
    # Create environment
    env = SmartHomeEnergyEnv(render_mode="human")
    
    # Check if environment follows Gym interface
    print("Checking environment compatibility...")
    try:
        check_env(env)
        print("✓ Environment is compatible with Gymnasium!")
    except Exception as e:
        print(f"✗ Environment check failed: {e}")
        return
    
    print(f"\nObservation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    
    # Test random episodes
    print("\n" + "=" * 50)
    print("Testing Random Policy")
    print("=" * 50)
    
    episodes = 3
    for episode in range(episodes):
        print(f"\nEpisode {episode + 1}:")
        obs, info = env.reset(seed=42 + episode)
        total_reward = 0
        episode_costs = []
        episode_socs = []
        
        for step in range(24):
            # Random action
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            total_reward += reward
            episode_costs.append(info['total_cost'])
            episode_socs.append(info['battery_soc'])
            
            if step % 6 == 0:  # Print every 6 hours
                print(f"  Hour {step:2d}: SOC={info['battery_soc']:.2f}, "
                      f"Cost=${info['total_cost']:.2f}, Reward={reward:.3f}")
            
            if terminated or truncated:
                break
        
        print(f"  Final: Total Reward={total_reward:.2f}, Total Cost=${info['total_cost']:.2f}")
    
    env.close()


def train_agent():
    """Train a PPO agent on the environment."""
    print("\n" + "=" * 50)
    print("Training PPO Agent")
    print("=" * 50)
    
    # Create environment
    env = SmartHomeEnergyEnv()
    
    # Create PPO model
    model = PPO(
        "MlpPolicy", 
        env, 
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        tensorboard_log="./tensorboard_logs/"
    )
    
    # Train the model
    print("Training for 10,000 steps...")
    model.learn(total_timesteps=10000)
    
    # Save the model
    model.save("smart_home_ppo")
    print("Model saved as 'smart_home_ppo'")
    
    return model, env


def evaluate_agent(model, env, episodes=5):
    """Evaluate the trained agent."""
    print("\n" + "=" * 50)
    print("Evaluating Trained Agent")
    print("=" * 50)
    
    episode_rewards = []
    episode_costs = []
    
    for episode in range(episodes):
        obs, info = env.reset(seed=100 + episode)
        total_reward = 0
        
        for step in range(24):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            
            if terminated or truncated:
                break
        
        episode_rewards.append(total_reward)
        episode_costs.append(info['total_cost'])
        print(f"Episode {episode + 1}: Reward={total_reward:.2f}, Cost=${info['total_cost']:.2f}")
    
    print(f"\nAverage Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Average Cost: ${np.mean(episode_costs):.2f} ± ${np.std(episode_costs):.2f}")
    
    return episode_rewards, episode_costs


def visualize_episode(model, env):
    """Visualize a single episode."""
    print("\n" + "=" * 50)
    print("Visualizing Episode")
    print("=" * 50)
    
    obs, info = env.reset(seed=123)
    
    # Data collection
    hours = []
    battery_socs = []
    loads = []
    solar_gen = []
    prices = []
    actions = []
    costs = []
    
    for step in range(24):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        hours.append(step)
        battery_socs.append(info['battery_soc'])
        loads.append(env.load_profile[step])
        solar_gen.append(env.solar_profile[step] if env.include_solar else 0)
        prices.append(env.price_profile[step])
        actions.append(action[0])
        costs.append(info['total_cost'])
        
        if terminated or truncated:
            break
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Smart Home Energy Management - Episode Visualization', fontsize=16)
    
    # Battery SOC
    axes[0, 0].plot(hours, battery_socs, 'b-', linewidth=2, label='Battery SOC')
    axes[0, 0].set_ylabel('State of Charge')
    axes[0, 0].set_title('Battery State of Charge')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_ylim(0, 1)
    
    # Load and Solar
    axes[0, 1].plot(hours, loads, 'r-', linewidth=2, label='Load')
    if env.include_solar:
        axes[0, 1].plot(hours, solar_gen, 'y-', linewidth=2, label='Solar')
    axes[0, 1].set_ylabel('Power (kW)')
    axes[0, 1].set_title('Load and Solar Generation')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Actions and Prices
    axes[1, 0].plot(hours, actions, 'g-', linewidth=2, label='Battery Action')
    axes[1, 0].set_ylabel('Action (-1 to 1)')
    axes[1, 0].set_xlabel('Hour')
    axes[1, 0].set_title('Battery Control Actions')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # Electricity prices
    axes[1, 1].plot(hours, prices, 'm-', linewidth=2, label='Price')
    axes[1, 1].set_ylabel('Price ($/kWh)')
    axes[1, 1].set_xlabel('Hour')
    axes[1, 1].set_title('Electricity Prices')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('smart_home_episode.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Episode completed with total cost: ${costs[-1]:.2f}")
    print("Visualization saved as 'smart_home_episode.png'")


def main():
    """Main function to run all tests."""
    # Test basic functionality
    test_environment()
    
    # Train agent
    model, env = train_agent()
    
    # Evaluate agent
    evaluate_agent(model, env)
    
    # Visualize episode
    try:
        visualize_episode(model, env)
    except ImportError:
        print("Matplotlib not available for visualization")
    
    env.close()


if __name__ == "__main__":
    main()
