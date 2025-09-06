"""
Comprehensive evaluation script for the trained PPO model on SmartHomeEnv.

This script:
1. Runs the model for multiple evaluation episodes (30 days)
2. Logs detailed metrics for each step
3. Stores results in pandas DataFrame
4. Creates comprehensive visualizations
5. Compares PPO agent with baseline policies
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
from stable_baselines3 import PPO
import os
import sys
import seaborn as sns

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from src.environment.smart_home_env import SmartHomeEnergyEnv


class BaselinePolicy:
    """Simple baseline policy for comparison."""
    
    def __init__(self, policy_type="time_based"):
        self.policy_type = policy_type
    
    def predict(self, obs, hour):
        """
        Predict action based on simple rules.
        
        Args:
            obs: Current observation
            hour: Current hour of day (0-23)
        
        Returns:
            action: Battery control action [-1, 1]
        """
        if self.policy_type == "time_based":
            # Charge at night (11 PM - 6 AM), discharge during peak (6 PM - 10 PM)
            if 23 <= hour or hour <= 6:  # Night hours - charge
                return np.array([0.8])
            elif 18 <= hour <= 22:  # Evening peak - discharge
                return np.array([-0.8])
            else:  # Day hours - idle
                return np.array([0.0])
        
        elif self.policy_type == "price_based":
            # Simple price-based strategy
            price = obs[3] if len(obs) > 3 else 0.12  # Default price
            if price < 0.10:  # Low price - charge
                return np.array([0.9])
            elif price > 0.20:  # High price - discharge
                return np.array([-0.9])
            else:  # Medium price - idle
                return np.array([0.0])
        
        else:  # Random policy
            return np.array([np.random.uniform(-1, 1)])


def run_policy_evaluation(policy, policy_name, env, num_episodes=30):
    """Run evaluation for a single policy."""
    print(f"  Evaluating {policy_name}...")
    
    results = []
    
    for episode in range(num_episodes):
        if (episode + 1) % 10 == 0:
            print(f"    Episode {episode + 1}/{num_episodes}")
        
        obs, info = env.reset(seed=42 + episode)
        
        episode_data = {
            'episode': episode,
            'policy': policy_name,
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
        
        total_cost = 0
        
        for step in range(24):
            # Get action from policy
            if policy_name == 'ppo':
                action, _ = policy.predict(obs, deterministic=True)
            else:
                action = policy.predict(obs, step)
            
            # Store current state
            current_load = env.load_profile[env.current_step]
            current_solar = env.solar_profile[env.current_step]
            current_price = env.price_profile[env.current_step]
            
            # Execute action
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Calculate powers and cost
            battery_power = action[0] * env.max_charge_rate
            net_load = current_load - current_solar
            grid_power = net_load + battery_power
            step_cost = max(0, grid_power) * current_price
            total_cost += step_cost
            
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
            
            if terminated or truncated:
                break
        
        episode_data['total_cost'] = total_cost
        results.append(episode_data)
    
    return results


def create_comprehensive_dataframe(all_results):
    """Convert results to pandas DataFrame for analysis."""
    print("Creating comprehensive DataFrame...")
    
    all_rows = []
    daily_stats = []
    
    for policy_name, policy_results in all_results.items():
        for episode_data in policy_results:
            episode = episode_data['episode']
            policy = episode_data['policy']
            total_cost = episode_data['total_cost']
            
            # Daily statistics
            daily_stats.append({
                'episode': episode,
                'policy': policy,
                'total_cost': total_cost,
                'total_reward': sum(episode_data['reward']),
                'avg_soc': np.mean(episode_data['soc']),
                'min_soc': np.min(episode_data['soc']),
                'max_soc': np.max(episode_data['soc']),
                'total_load': sum(episode_data['load']),
                'total_solar': sum(episode_data['solar']),
                'avg_price': np.mean(episode_data['price'])
            })
            
            # Detailed step data
            for step in range(len(episode_data['steps'])):
                all_rows.append({
                    'episode': episode,
                    'policy': policy,
                    'step': episode_data['steps'][step],
                    'hour': episode_data['steps'][step],
                    'soc': episode_data['soc'][step],
                    'load': episode_data['load'][step],
                    'solar': episode_data['solar'][step],
                    'price': episode_data['price'][step],
                    'action': episode_data['action'][step],
                    'battery_power': episode_data['battery_power'][step],
                    'grid_power': episode_data['grid_power'][step],
                    'step_cost': episode_data['cost'][step],
                    'reward': episode_data['reward'][step]
                })
    
    df = pd.DataFrame(all_rows)
    daily_df = pd.DataFrame(daily_stats)
    
    print(f"✓ Created DataFrame with {len(df)} rows")
    return df, daily_df


def plot_sample_day_analysis(df, episode_num=0, save_path=None, output_dir="../outputs"):
    """Create detailed time-series plot for a sample day."""
    if save_path is None:
        save_path = os.path.join(output_dir, "images", "sample_day_analysis.png")
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    episode_data = df[df['episode'] == episode_num]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'Sample Day Analysis - Episode {episode_num}', fontsize=16, fontweight='bold')
    
    policies = episode_data['policy'].unique()
    colors = ['blue', 'red', 'green', 'orange']
    policy_colors = dict(zip(policies, colors[:len(policies)]))
    
    hours = np.arange(24)
    
    for policy in policies:
        policy_data = episode_data[episode_data['policy'] == policy]
        color = policy_colors[policy]
        
        # SOC plot
        axes[0, 0].plot(hours, policy_data['soc'], label=policy, color=color, linewidth=2)
        axes[0, 0].set_title('Battery State of Charge')
        axes[0, 0].set_ylabel('SOC')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
        
        # Action plot
        axes[0, 1].plot(hours, policy_data['action'], label=policy, color=color, linewidth=2)
        axes[0, 1].set_title('Battery Actions')
        axes[0, 1].set_ylabel('Action [-1, 1]')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend()
        
        # Cost plot
        axes[0, 2].plot(hours, policy_data['step_cost'], label=policy, color=color, linewidth=2)
        axes[0, 2].set_title('Hourly Cost')
        axes[0, 2].set_ylabel('Cost ($)')
        axes[0, 2].grid(True, alpha=0.3)
        axes[0, 2].legend()
    
    # Load and Solar (same for all policies)
    first_policy_data = episode_data[episode_data['policy'] == policies[0]]
    
    axes[1, 0].plot(hours, first_policy_data['load'], label='Load', color='black', linewidth=2)
    axes[1, 0].plot(hours, first_policy_data['solar'], label='Solar', color='yellow', linewidth=2)
    axes[1, 0].set_title('Load and Solar Generation')
    axes[1, 0].set_ylabel('Power (kW)')
    axes[1, 0].set_xlabel('Hour')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    # Price
    axes[1, 1].plot(hours, first_policy_data['price'], color='purple', linewidth=2)
    axes[1, 1].set_title('Electricity Prices')
    axes[1, 1].set_ylabel('Price ($/kWh)')
    axes[1, 1].set_xlabel('Hour')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Grid Power
    for policy in policies:
        policy_data = episode_data[episode_data['policy'] == policy]
        color = policy_colors[policy]
        axes[1, 2].plot(hours, policy_data['grid_power'], label=policy, color=color, linewidth=2)
    
    axes[1, 2].set_title('Grid Power Usage')
    axes[1, 2].set_ylabel('Power (kW)')
    axes[1, 2].set_xlabel('Hour')
    axes[1, 2].grid(True, alpha=0.3)
    axes[1, 2].legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Sample day analysis saved to {save_path}")


def plot_policy_comparison(daily_stats, save_path=None, output_dir="../outputs"):
    """Create comprehensive policy comparison plots."""
    if save_path is None:
        save_path = os.path.join(output_dir, "images", "policy_comparison.png")
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Policy Comparison Analysis', fontsize=16, fontweight='bold')
    
    # Cost comparison
    cost_by_policy = daily_stats.groupby('policy')['total_cost'].agg(['mean', 'std']).reset_index()
    axes[0, 0].bar(cost_by_policy['policy'], cost_by_policy['mean'], 
                   yerr=cost_by_policy['std'], capsize=5)
    axes[0, 0].set_title('Average Daily Cost by Policy')
    axes[0, 0].set_ylabel('Cost ($)')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # Reward comparison
    reward_by_policy = daily_stats.groupby('policy')['total_reward'].agg(['mean', 'std']).reset_index()
    axes[0, 1].bar(reward_by_policy['policy'], reward_by_policy['mean'], 
                   yerr=reward_by_policy['std'], capsize=5)
    axes[0, 1].set_title('Average Daily Reward by Policy')
    axes[0, 1].set_ylabel('Reward')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # SOC usage
    soc_by_policy = daily_stats.groupby('policy')['avg_soc'].agg(['mean', 'std']).reset_index()
    axes[1, 0].bar(soc_by_policy['policy'], soc_by_policy['mean'], 
                   yerr=soc_by_policy['std'], capsize=5)
    axes[1, 0].set_title('Average State of Charge by Policy')
    axes[1, 0].set_ylabel('SOC')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # Cost distribution
    sns.boxplot(data=daily_stats, x='policy', y='total_cost', ax=axes[1, 1])
    axes[1, 1].set_title('Cost Distribution by Policy')
    axes[1, 1].set_ylabel('Cost ($)')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Policy comparison plots saved to {save_path}")


def main(model_path=None, output_dir="../outputs"):
    """Main function to run comprehensive evaluation."""
    
    print("Starting Comprehensive PPO Model Evaluation")
    print("="*60)
    
    # Configuration
    if model_path is None:
        model_path = os.path.join(output_dir, "models", "smart_home_ppo_final.zip")
    
    num_episodes = 30  # 30 days of evaluation
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"Error: Model file {model_path} not found!")
        print("Please ensure the training has completed and the model is saved.")
        return
    
    # Create output directories
    os.makedirs(os.path.join(output_dir, "data"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "images"), exist_ok=True)
    
    # Load trained model
    ppo_model = PPO.load(model_path)
    print(f"✓ Loaded PPO model from {model_path}")
    
    # Initialize environment and baseline policies
    env = SmartHomeEnergyEnv()
    baseline_time = BaselinePolicy("time_based")
    baseline_price = BaselinePolicy("price_based")
    baseline_random = BaselinePolicy("random")
    
    # Run evaluations
    print(f"\nRunning evaluation for {num_episodes} episodes...")
    
    all_results = {}
    
    # PPO evaluation
    all_results['ppo'] = run_policy_evaluation(ppo_model, 'ppo', env, num_episodes)
    
    # Baseline evaluations
    all_results['baseline_time'] = run_policy_evaluation(baseline_time, 'baseline_time', env, num_episodes)
    all_results['baseline_price'] = run_policy_evaluation(baseline_price, 'baseline_price', env, num_episodes)
    all_results['baseline_random'] = run_policy_evaluation(baseline_random, 'baseline_random', env, num_episodes)
    
    # Create DataFrames
    print("\nProcessing results...")
    df, daily_stats = create_comprehensive_dataframe(all_results)
    
    if df.empty:
        print("No data generated. Evaluation failed.")
        return
    
    print(f"✓ Generated DataFrame with {len(df)} rows and {len(df.columns)} columns")
    
    # Save data
    data_dir = os.path.join(output_dir, "data")
    df.to_csv(os.path.join(data_dir, "detailed_evaluation_results.csv"), index=False)
    daily_stats.to_csv(os.path.join(data_dir, "daily_summary_statistics.csv"), index=False)
    print(f"✓ Saved detailed results to {data_dir}")
    
    # Create visualizations
    print("\nCreating visualizations...")
    images_dir = os.path.join(output_dir, "images")
    
    plot_sample_day_analysis(df, episode_num=0, output_dir=output_dir)
    plot_policy_comparison(daily_stats, output_dir=output_dir)
    
    # Print summary statistics
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    
    summary = daily_stats.groupby('policy')['total_cost'].agg(['mean', 'std', 'min', 'max'])
    print("\nDaily Cost Statistics by Policy:")
    print(summary)
    
    print(f"\nEvaluation period: {num_episodes} days")
    print(f"Output directory: {os.path.abspath(output_dir)}")
    print("\nGenerated files:")
    print("  - detailed_evaluation_results.csv")
    print("  - daily_summary_statistics.csv") 
    print("  - sample_day_analysis.png")
    print("  - policy_comparison.png")
    print("\nAll evaluation data and visualizations are ready for analysis!")


if __name__ == "__main__":
    main()
