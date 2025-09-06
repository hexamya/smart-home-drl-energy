"""
PPO Training Script for Smart Home Energy Management Environment.

This script trains a PPO agent using Stable-Baselines3 on the custom SmartHomeEnv.
It includes:
- Multiple environment instances using DummyVecEnv
- Specified hyperparameters
- Model saving and loading
- Evaluation with detailed logging
"""

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback
from smart_home_env import SmartHomeEnergyEnv
import os
import time


def make_env():
    """Factory function to create environment instances."""
    def _init():
        return SmartHomeEnergyEnv(
            battery_capacity=10.0,
            max_charge_rate=3.0,
            episode_length=24,
            include_solar=True
        )
    return _init


def train_ppo_agent():
    """Train PPO agent on Smart Home Environment."""
    print("=" * 60)
    print("Training PPO Agent on Smart Home Energy Environment")
    print("=" * 60)
    
    # Hyperparameters as specified
    learning_rate = 3e-4
    n_steps = 2048
    batch_size = 64
    gamma = 0.99
    total_timesteps = 200000
    n_envs = 4  # Number of parallel environments
    
    print(f"Configuration:")
    print(f"  - Learning rate: {learning_rate}")
    print(f"  - Steps per update: {n_steps}")
    print(f"  - Batch size: {batch_size}")
    print(f"  - Discount factor (gamma): {gamma}")
    print(f"  - Total timesteps: {total_timesteps:,}")
    print(f"  - Number of environments: {n_envs}")
    print()
    
    # Create vectorized environment with multiple instances
    print("Creating vectorized environment...")
    vec_env = make_vec_env(
        make_env(),
        n_envs=n_envs,
        vec_env_cls=DummyVecEnv
    )
    print(f"✓ Created {n_envs} environment instances")
    
    # Create evaluation environment (single instance)
    eval_env = SmartHomeEnergyEnv()
    
    # Create PPO model with specified hyperparameters
    print("Creating PPO model...")
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        gamma=gamma,
        verbose=1,
        tensorboard_log="./tensorboard_logs/"
    )
    print("✓ PPO model created")
    
    # Setup evaluation callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./best_model/",
        log_path="./eval_logs/",
        eval_freq=10000,  # Evaluate every 10k steps
        deterministic=True,
        render=False
    )
    
    # Train the model
    print(f"\nStarting training for {total_timesteps:,} timesteps...")
    start_time = time.time()
    
    model.learn(
        total_timesteps=total_timesteps,
        callback=eval_callback,
        tb_log_name="PPO_SmartHome"
    )
    
    training_time = time.time() - start_time
    print(f"✓ Training completed in {training_time:.2f} seconds")
    
    # Save the final model
    model_path = "smart_home_ppo_final.zip"
    model.save(model_path)
    print(f"✓ Model saved to {model_path}")
    
    # Close environments
    vec_env.close()
    eval_env.close()
    
    return model_path


def evaluate_trained_model(model_path):
    """Load and evaluate the trained model on a single episode."""
    print("\n" + "=" * 60)
    print("Evaluating Trained Model")
    print("=" * 60)
    
    # Create single evaluation environment
    env = SmartHomeEnergyEnv(render_mode="human")
    
    # Load the trained model
    print(f"Loading model from {model_path}...")
    model = PPO.load(model_path)
    print("✓ Model loaded successfully")
    
    # Run evaluation episode
    print("\nRunning evaluation episode...")
    obs, info = env.reset(seed=42)
    
    # Track episode data
    episode_data = {
        'steps': [],
        'soc': [],
        'load': [],
        'solar': [],
        'price': [],
        'action': [],
        'battery_power': [],
        'grid_power': [],
        'cost': [],
        'reward': []
    }
    
    total_reward = 0
    step_costs = []
    
    for step in range(24):
        # Get action from trained model
        action, _ = model.predict(obs, deterministic=True)
        
        # Store current state
        current_load = env.load_profile[env.current_step]
        current_solar = env.solar_profile[env.current_step]
        current_price = env.price_profile[env.current_step]
        
        # Execute action
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Calculate battery and grid power for logging
        battery_power = action[0] * env.max_charge_rate
        net_load = current_load - current_solar
        grid_power = net_load + battery_power
        step_cost = max(0, grid_power) * current_price
        
        # Store step data
        episode_data['steps'].append(step)
        episode_data['soc'].append(info['battery_soc'])
        episode_data['load'].append(current_load)
        episode_data['solar'].append(current_solar)
        episode_data['price'].append(current_price)
        episode_data['action'].append(action[0])
        episode_data['battery_power'].append(battery_power)
        episode_data['grid_power'].append(grid_power)
        episode_data['cost'].append(step_cost)
        episode_data['reward'].append(reward)
        
        total_reward += reward
        step_costs.append(step_cost)
        
        # Print step-by-step details
        print(f"Step {step:2d}: SOC={info['battery_soc']:.3f}, "
              f"Grid={grid_power:5.2f}kW, Cost=${step_cost:.4f}, "
              f"Action={action[0]:5.2f}")
        
        if terminated or truncated:
            break
    
    # Print final results
    total_electricity_cost = sum(step_costs)
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Total electricity cost: ${total_electricity_cost:.4f}")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Average hourly cost: ${total_electricity_cost/24:.4f}")
    print(f"Final battery SOC: {info['battery_soc']:.3f}")
    print(f"Total battery usage: {info['total_battery_usage']:.2f} kWh")
    
    # Create visualization
    create_evaluation_plots(episode_data, total_electricity_cost)
    
    env.close()
    return total_electricity_cost, episode_data


def create_evaluation_plots(episode_data, total_cost):
    """Create visualization plots for the evaluation episode."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'PPO Agent Evaluation - Total Cost: ${total_cost:.4f}', fontsize=16)
    
    hours = range(24)
    
    # Plot 1: Battery SOC and Actions
    ax1 = axes[0, 0]
    ax1_twin = ax1.twinx()
    
    line1 = ax1.plot(hours, episode_data['soc'], 'b-', linewidth=2, label='Battery SOC')
    ax1.set_ylabel('Battery SOC', color='b')
    ax1.set_ylim(0, 1)
    ax1.tick_params(axis='y', labelcolor='b')
    
    line2 = ax1_twin.plot(hours, episode_data['action'], 'r-', linewidth=2, label='Action')
    ax1_twin.set_ylabel('Action (Charge/Discharge)', color='r')
    ax1_twin.set_ylim(-1, 1)
    ax1_twin.tick_params(axis='y', labelcolor='r')
    
    ax1.set_xlabel('Hour')
    ax1.set_title('Battery SOC and Control Actions')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Power Flows
    ax2 = axes[0, 1]
    ax2.plot(hours, episode_data['load'], 'orange', linewidth=2, label='Load')
    ax2.plot(hours, episode_data['solar'], 'gold', linewidth=2, label='Solar')
    ax2.plot(hours, episode_data['grid_power'], 'red', linewidth=2, label='Grid Power')
    ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Hour')
    ax2.set_ylabel('Power (kW)')
    ax2.set_title('Power Flows')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Electricity Prices and Costs
    ax3 = axes[1, 0]
    ax3_twin = ax3.twinx()
    
    line3 = ax3.bar(hours, episode_data['cost'], alpha=0.7, color='red', label='Hourly Cost')
    ax3.set_ylabel('Cost ($)', color='red')
    ax3.tick_params(axis='y', labelcolor='red')
    
    line4 = ax3_twin.plot(hours, episode_data['price'], 'b-', linewidth=2, label='Price')
    ax3_twin.set_ylabel('Price ($/kWh)', color='blue')
    ax3_twin.tick_params(axis='y', labelcolor='blue')
    
    ax3.set_xlabel('Hour')
    ax3.set_title('Electricity Prices and Costs')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Rewards
    ax4 = axes[1, 1]
    ax4.plot(hours, episode_data['reward'], 'green', linewidth=2, marker='o', markersize=4)
    ax4.set_xlabel('Hour')
    ax4.set_ylabel('Reward')
    ax4.set_title('Step Rewards')
    ax4.grid(True, alpha=0.3)
    ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig('smart_home_ppo_evaluation.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"✓ Evaluation plots saved to 'smart_home_ppo_evaluation.png'")


def main():
    """Main function to run training and evaluation."""
    print("Smart Home Energy Management - PPO Training")
    print("=" * 60)
    
    try:
        # Train the agent
        model_path = train_ppo_agent()
        
        # Evaluate the trained agent
        total_cost, episode_data = evaluate_trained_model(model_path)
        
        print("\n" + "=" * 60)
        print("TRAINING AND EVALUATION COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"Final model saved to: {model_path}")
        print(f"Evaluation cost: ${total_cost:.4f}")
        print("Check 'smart_home_ppo_evaluation.png' for detailed plots")
        
    except Exception as e:
        print(f"Error during training/evaluation: {e}")
        raise


if __name__ == "__main__":
    main()
