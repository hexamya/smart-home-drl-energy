"""
Quick evaluation script for a pre-trained or partially trained PPO model.
This script can be used to evaluate an existing model while training is still in progress.
"""

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from smart_home_env import SmartHomeEnergyEnv
import os
import glob


def find_latest_model():
    """Find the most recent model file."""
    # Look for the final model first
    if os.path.exists("smart_home_ppo_final.zip"):
        return "smart_home_ppo_final.zip"
    
    # Look for best model from evaluation callback
    best_model_path = os.path.join("best_model", "best_model.zip")
    if os.path.exists(best_model_path):
        return best_model_path
    
    # Look for any existing saved model
    model_files = glob.glob("smart_home_ppo*.zip")
    if model_files:
        return sorted(model_files)[-1]  # Return the most recent one
    
    return None


def quick_evaluate_model(model_path=None, num_episodes=5):
    """Quickly evaluate a model on multiple episodes."""
    
    if model_path is None:
        model_path = find_latest_model()
    
    if model_path is None:
        print("No trained model found. Please wait for training to complete or provide a model path.")
        return
    
    print(f"Evaluating model: {model_path}")
    
    # Create environment
    env = SmartHomeEnergyEnv()
    
    # Load model
    try:
        model = PPO.load(model_path)
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        return
    
    # Run multiple evaluation episodes
    total_costs = []
    episode_rewards = []
    
    for episode in range(num_episodes):
        print(f"\n--- Episode {episode + 1} ---")
        obs, info = env.reset(seed=42 + episode)
        
        episode_cost = 0
        episode_reward = 0
        soc_history = []
        grid_power_history = []
        
        for step in range(24):
            # Get action from model
            action, _ = model.predict(obs, deterministic=True)
            
            # Store current state info
            current_load = env.load_profile[env.current_step]
            current_solar = env.solar_profile[env.current_step]
            current_price = env.price_profile[env.current_step]
            
            # Execute step
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Calculate costs
            battery_power = action[0] * env.max_charge_rate
            net_load = current_load - current_solar
            grid_power = net_load + battery_power
            step_cost = max(0, grid_power) * current_price
            
            episode_cost += step_cost
            episode_reward += reward
            
            soc_history.append(info['battery_soc'])
            grid_power_history.append(grid_power)
            
            if terminated or truncated:
                break
        
        total_costs.append(episode_cost)
        episode_rewards.append(episode_reward)
        
        print(f"Episode {episode + 1}: Cost=${episode_cost:.4f}, Reward={episode_reward:.2f}")
        print(f"Final SOC: {info['battery_soc']:.3f}, Avg Grid Power: {np.mean(grid_power_history):.2f}kW")
    
    # Summary statistics
    print("\n" + "="*50)
    print("EVALUATION SUMMARY")
    print("="*50)
    print(f"Episodes evaluated: {num_episodes}")
    print(f"Average cost: ${np.mean(total_costs):.4f} ± ${np.std(total_costs):.4f}")
    print(f"Average reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Best episode cost: ${np.min(total_costs):.4f}")
    print(f"Worst episode cost: ${np.max(total_costs):.4f}")
    
    env.close()
    return np.mean(total_costs), total_costs


def detailed_single_episode_evaluation(model_path=None):
    """Run a detailed evaluation of a single episode with step-by-step logging."""
    
    if model_path is None:
        model_path = find_latest_model()
    
    if model_path is None:
        print("No trained model found. Please wait for training to complete.")
        return
    
    print(f"\nDetailed evaluation using model: {model_path}")
    print("="*60)
    
    # Create environment
    env = SmartHomeEnergyEnv()
    
    # Load model
    model = PPO.load(model_path)
    
    # Run detailed episode
    obs, info = env.reset(seed=42)
    
    print("Step | SOC   | Load  | Solar | Price | Action | Battery | Grid   | Cost")
    print("-----|-------|-------|-------|-------|--------|---------|--------|---------")
    
    total_cost = 0
    step_data = []
    
    for step in range(24):
        # Get action
        action, _ = model.predict(obs, deterministic=True)
        
        # Current state
        current_load = env.load_profile[env.current_step]
        current_solar = env.solar_profile[env.current_step]
        current_price = env.price_profile[env.current_step]
        
        # Execute step
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Calculate power flows
        battery_power = action[0] * env.max_charge_rate
        net_load = current_load - current_solar
        grid_power = net_load + battery_power
        step_cost = max(0, grid_power) * current_price
        
        total_cost += step_cost
        
        # Store data
        step_data.append({
            'step': step,
            'soc': info['battery_soc'],
            'load': current_load,
            'solar': current_solar,
            'price': current_price,
            'action': action[0],
            'battery_power': battery_power,
            'grid_power': grid_power,
            'cost': step_cost
        })
        
        # Print step details
        print(f"{step:4d} | {info['battery_soc']:.3f} | {current_load:.2f} | "
              f"{current_solar:.2f} | {current_price:.3f} | {action[0]:6.2f} | "
              f"{battery_power:7.2f} | {grid_power:6.2f} | ${step_cost:.4f}")
        
        if terminated or truncated:
            break
    
    print("="*60)
    print(f"TOTAL ELECTRICITY COST: ${total_cost:.4f}")
    print(f"Final battery SOC: {info['battery_soc']:.3f}")
    print(f"Total battery usage: {info['total_battery_usage']:.2f} kWh")
    
    env.close()
    return total_cost, step_data


if __name__ == "__main__":
    print("Smart Home Energy Management - Model Evaluation")
    print("="*60)
    
    # Check if we have a model to evaluate
    model_path = find_latest_model()
    
    if model_path:
        print(f"Found model: {model_path}")
        
        # Run quick multi-episode evaluation
        print("\n1. Running multi-episode evaluation...")
        avg_cost, all_costs = quick_evaluate_model(model_path, num_episodes=3)
        
        # Run detailed single episode evaluation
        print("\n2. Running detailed single episode evaluation...")
        detailed_cost, step_data = detailed_single_episode_evaluation(model_path)
        
        print(f"\nEvaluation completed!")
        print(f"Multi-episode average cost: ${avg_cost:.4f}")
        print(f"Detailed episode cost: ${detailed_cost:.4f}")
        
    else:
        print("No trained model found yet.")
        print("Please wait for training to complete or check if training is running.")
        
        # Check if training is in progress by looking for tensorboard logs
        if os.path.exists("tensorboard_logs"):
            print("\nTraining appears to be in progress (tensorboard logs found).")
            print("You can run this script again once training completes.")
