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
import os
import sys
import time

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from src.environment.smart_home_env import SmartHomeEnergyEnv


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


def train_ppo_agent(output_dir="../outputs"):
    """Train PPO agent on Smart Home Environment."""
    print("=" * 60)
    print("Training PPO Agent on Smart Home Energy Environment")
    print("=" * 60)
    
    # Create output directories
    models_dir = os.path.join(output_dir, "models")
    logs_dir = os.path.join(output_dir, "logs") 
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    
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
        tensorboard_log=os.path.join(logs_dir, "tensorboard")
    )
    print("✓ PPO model created")
    
    # Setup evaluation callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(models_dir, "best_model"),
        log_path=os.path.join(logs_dir, "eval_logs"),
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
    model_path = os.path.join(models_dir, "smart_home_ppo_final.zip")
    model.save(model_path)
    print(f"✓ Model saved to {model_path}")
    
    # Close environments
    vec_env.close()
    eval_env.close()
    
    return model_path


def main():
    """Main function to run training."""
    print("Smart Home Energy Management - PPO Training")
    print("=" * 60)
    
    try:
        # Train the agent
        model_path = train_ppo_agent()
        
        print("\n" + "=" * 60)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"Final model saved to: {model_path}")
        
    except Exception as e:
        print(f"Error during training: {e}")
        raise


if __name__ == "__main__":
    main()
