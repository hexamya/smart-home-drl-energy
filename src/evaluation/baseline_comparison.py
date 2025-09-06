"""
Rule-based Baseline Implementation and Comparison for SmartHomeEnv

This script implements simple rule-based baseline policies and compares them
with the trained PPO agent.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
import os
import sys

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from src.environment.smart_home_env import SmartHomeEnergyEnv


class RuleBasedBaseline:
    """
    Simple rule-based baseline policy for smart home energy management.
    
    Policy rules:
    1. During off-peak hours (low price): charge battery at max rate until full
    2. During peak hours (high price): discharge battery at max rate until empty
    3. Otherwise: do nothing (idle)
    """
    
    def __init__(self, low_price_threshold=0.10, high_price_threshold=0.20):
        """
        Initialize the rule-based baseline.
        
        Args:
            low_price_threshold: Price below which to charge (off-peak)
            high_price_threshold: Price above which to discharge (peak)
        """
        self.low_price_threshold = low_price_threshold
        self.high_price_threshold = high_price_threshold
    
    def predict(self, obs, deterministic=True):
        """
        Predict action based on simple rules.
        
        Args:
            obs: Current observation [battery_soc, load, solar, price, sin_hour, cos_hour]
            deterministic: Not used, for compatibility with PPO interface
        
        Returns:
            tuple: (action, None) for compatibility with PPO interface
        """
        # Extract current price from observation
        if len(obs) >= 4:
            current_price = obs[3]  # Price is the 4th element
            battery_soc = obs[0]    # SOC is the 1st element
        else:
            # Fallback if observation format is different
            current_price = 0.12
            battery_soc = 0.5
        
        # Rule 1: Off-peak hours (low price) - charge at max rate until full
        if current_price <= self.low_price_threshold and battery_soc < 1.0:
            return np.array([1.0]), None  # Max charge
        
        # Rule 2: Peak hours (high price) - discharge at max rate until empty
        elif current_price >= self.high_price_threshold and battery_soc > 0.0:
            return np.array([-1.0]), None  # Max discharge
        
        # Rule 3: Otherwise - do nothing (idle)
        else:
            return np.array([0.0]), None  # Idle


class NoBatteryBaseline:
    """
    No-battery baseline: always returns idle action (no battery usage).
    """
    
    def predict(self, obs, deterministic=True):
        """Always return idle action with proper return format."""
        return np.array([0.0]), None


def run_baseline_evaluation(policy, policy_name, episodes=30, seed_start=42, output_dir="../outputs"):
    """
    Run baseline policy for a given number of episodes.
    
    Args:
        policy: Policy object with predict method
        policy_name: Name of the policy for logging
        episodes: Number of episodes to run
        seed_start: Starting seed for reproducibility
        output_dir: Directory for outputs
    
    Returns:
        pandas.DataFrame: Results with per-step values
    """
    print(f"Running {policy_name} for {episodes} episodes...")
    
    env = SmartHomeEnergyEnv()
    results = []
    
    for episode in range(episodes):
        if (episode + 1) % 10 == 0:
            print(f"  Episode {episode + 1}/{episodes}")
        
        obs, info = env.reset(seed=seed_start + episode)
        
        for step in range(24):
            # Get action from policy
            action, _ = policy.predict(obs, deterministic=True)
            
            # Store current state before action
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
            
            # Store results
            results.append({
                'episode': episode,
                'step': step,
                'hour': step,
                'policy': policy_name,
                'soc': info['battery_soc'],
                'load': current_load,
                'solar': current_solar,
                'price': current_price,
                'action': action[0],
                'battery_power': battery_power,
                'grid_power': grid_power,
                'step_cost': step_cost,
                'reward': reward
            })
            
            if terminated or truncated:
                break
    
    return pd.DataFrame(results)


def load_ppo_results(episodes=30, output_dir="../outputs"):
    """
    Load PPO results from detailed evaluation file or run evaluation.
    """
    results_file = os.path.join(output_dir, "data", "detailed_evaluation_results.csv")
    
    if os.path.exists(results_file):
        print("Loading existing PPO results...")
        full_df = pd.read_csv(results_file)
        ppo_df = full_df[full_df['policy'] == 'ppo'].copy()
        if len(ppo_df) >= episodes * 24:
            return ppo_df.head(episodes * 24)
    
    # If no existing results, run PPO evaluation
    print("Running PPO evaluation...")
    model_path = os.path.join(output_dir, "models", "smart_home_ppo_final.zip")
    
    if not os.path.exists(model_path):
        print(f"Error: PPO model not found at {model_path}")
        return pd.DataFrame()
    
    model = PPO.load(model_path)
    env = SmartHomeEnergyEnv()
    
    results = []
    for episode in range(episodes):
        if (episode + 1) % 10 == 0:
            print(f"  Episode {episode + 1}/{episodes}")
        
        obs, info = env.reset(seed=42 + episode)
        
        for step in range(24):
            action, _ = model.predict(obs, deterministic=True)
            
            current_load = env.load_profile[env.current_step]
            current_solar = env.solar_profile[env.current_step]
            current_price = env.price_profile[env.current_step]
            
            obs, reward, terminated, truncated, info = env.step(action)
            
            battery_power = action[0] * env.max_charge_rate
            net_load = current_load - current_solar
            grid_power = net_load + battery_power
            step_cost = max(0, grid_power) * current_price
            
            results.append({
                'episode': episode,
                'step': step,
                'hour': step,
                'policy': 'ppo',
                'soc': info['battery_soc'],
                'load': current_load,
                'solar': current_solar,
                'price': current_price,
                'action': action[0],
                'battery_power': battery_power,
                'grid_power': grid_power,
                'step_cost': step_cost,
                'reward': reward
            })
            
            if terminated or truncated:
                break
    
    return pd.DataFrame(results)


def compute_statistics(df):
    """Compute summary statistics for each policy."""
    stats = {}
    
    for policy in df['policy'].unique():
        policy_df = df[df['policy'] == policy]
        daily_costs = policy_df.groupby('episode')['step_cost'].sum()
        daily_rewards = policy_df.groupby('episode')['reward'].sum()
        
        stats[policy] = {
            'mean_daily_cost': daily_costs.mean(),
            'std_daily_cost': daily_costs.std(),
            'mean_daily_reward': daily_rewards.mean(),
            'std_daily_reward': daily_rewards.std(),
            'total_episodes': len(daily_costs)
        }
    
    return stats


def plot_cost_comparison(stats, save_path=None, output_dir="../outputs"):
    """Create cost comparison chart."""
    if save_path is None:
        save_path = os.path.join(output_dir, "images", "baseline_cost_comparison.png")
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    policies = list(stats.keys())
    means = [stats[policy]['mean_daily_cost'] for policy in policies]
    stds = [stats[policy]['std_daily_cost'] for policy in policies]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.bar(policies, means, yerr=stds, capsize=5, alpha=0.7)
    
    # Color bars differently
    colors = ['blue', 'red', 'green', 'orange']
    for bar, color in zip(bars, colors[:len(bars)]):
        bar.set_color(color)
    
    ax.set_title('Average Daily Cost Comparison', fontsize=14, fontweight='bold')
    ax.set_ylabel('Average Daily Cost ($)', fontsize=12)
    ax.set_xlabel('Policy', fontsize=12)
    ax.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, (mean, std) in enumerate(zip(means, stds)):
        ax.text(i, mean + std + 0.05, f'${mean:.3f}', 
                ha='center', va='bottom', fontweight='bold')
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Cost comparison chart saved to {save_path}")


def plot_sample_day(df, policy_name, episode_num=0, save_path=None, output_dir="../outputs"):
    """Create detailed day analysis plot for a specific policy."""
    if save_path is None:
        save_path = os.path.join(output_dir, "images", f"{policy_name}_day_analysis.png")
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    episode_data = df[(df['policy'] == policy_name) & (df['episode'] == episode_num)]
    
    if episode_data.empty:
        print(f"No data found for {policy_name} episode {episode_num}")
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'{policy_name.title()} Policy - Sample Day Analysis', fontsize=16, fontweight='bold')
    
    hours = episode_data['hour']
    
    # SOC
    axes[0, 0].plot(hours, episode_data['soc'], 'b-', linewidth=2)
    axes[0, 0].set_title('Battery State of Charge')
    axes[0, 0].set_ylabel('SOC')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Action
    axes[0, 1].plot(hours, episode_data['action'], 'r-', linewidth=2)
    axes[0, 1].set_title('Battery Actions')
    axes[0, 1].set_ylabel('Action [-1, 1]')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Hourly cost
    axes[0, 2].plot(hours, episode_data['step_cost'], 'g-', linewidth=2)
    axes[0, 2].set_title('Hourly Cost')
    axes[0, 2].set_ylabel('Cost ($)')
    axes[0, 2].grid(True, alpha=0.3)
    
    # Load and Solar
    axes[1, 0].plot(hours, episode_data['load'], 'k-', linewidth=2, label='Load')
    axes[1, 0].plot(hours, episode_data['solar'], 'y-', linewidth=2, label='Solar')
    axes[1, 0].set_title('Load and Solar Generation')
    axes[1, 0].set_ylabel('Power (kW)')
    axes[1, 0].set_xlabel('Hour')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    # Price
    axes[1, 1].plot(hours, episode_data['price'], 'm-', linewidth=2)
    axes[1, 1].set_title('Electricity Prices')
    axes[1, 1].set_ylabel('Price ($/kWh)')
    axes[1, 1].set_xlabel('Hour')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Grid Power
    axes[1, 2].plot(hours, episode_data['grid_power'], 'c-', linewidth=2)
    axes[1, 2].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    axes[1, 2].set_title('Grid Power Usage')
    axes[1, 2].set_ylabel('Power (kW)')
    axes[1, 2].set_xlabel('Hour')
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ {policy_name} day analysis saved to {save_path}")


def main(output_dir="../outputs"):
    """Main function to run baseline comparison analysis."""
    
    print("Rule-Based Baseline Implementation and Comparison")
    print("="*60)
    
    # Configuration
    episodes = 30
    
    # Create output directories
    os.makedirs(os.path.join(output_dir, "data"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "images"), exist_ok=True)
    
    # Initialize policies
    rule_baseline = RuleBasedBaseline(low_price_threshold=0.10, high_price_threshold=0.20)
    no_battery = NoBatteryBaseline()
    
    print(f"\nRunning evaluation for {episodes} episodes...")
    print("Policy configurations:")
    print("  - Rule Baseline: Charge when price ≤ $0.10, discharge when price ≥ $0.20")
    print("  - No Battery: Always idle (no battery usage)")
    print("  - PPO: Trained reinforcement learning agent")
    
    # Run evaluations
    print("\n" + "-"*40)
    
    # 1. Load or generate PPO results
    ppo_df = load_ppo_results(episodes, output_dir)
    
    # 2. Run rule-based baseline
    rule_df = run_baseline_evaluation(rule_baseline, "rule_baseline", episodes, output_dir=output_dir)
    
    # 3. Run no-battery baseline
    no_battery_df = run_baseline_evaluation(no_battery, "no_battery", episodes, output_dir=output_dir)
    
    # Combine all results
    all_df = pd.concat([ppo_df, rule_df, no_battery_df], ignore_index=True)
    
    # Save combined results
    data_path = os.path.join(output_dir, "data", "baseline_comparison_results.csv")
    all_df.to_csv(data_path, index=False)
    print(f"✓ Saved combined results to {data_path}")
    
    # Compute statistics
    print("\n" + "-"*40)
    print("Computing statistics...")
    stats = compute_statistics(all_df)
    
    # Print comparison results
    print("\n" + "="*60)
    print("BASELINE COMPARISON RESULTS")
    print("="*60)
    
    print(f"Evaluation period: {episodes} days")
    print()
    
    for policy, policy_stats in stats.items():
        print(f"{policy.upper().replace('_', ' ')}:")
        print(f"  Average daily cost: ${policy_stats['mean_daily_cost']:.4f} ± ${policy_stats['std_daily_cost']:.4f}")
        print(f"  Average daily reward: {policy_stats['mean_daily_reward']:.2f} ± {policy_stats['std_daily_reward']:.2f}")
        print()
    
    # Create visualizations
    print("Creating visualizations...")
    
    # Cost comparison chart
    plot_cost_comparison(stats, output_dir=output_dir)
    
    # Sample day analysis for rule baseline
    plot_sample_day(all_df, "rule_baseline", episode_num=0, output_dir=output_dir)
    
    print("\n" + "="*60)
    print("BASELINE ANALYSIS COMPLETED!")
    print("="*60)
    print(f"Output directory: {os.path.abspath(output_dir)}")
    print("Generated files:")
    print("  - baseline_comparison_results.csv")
    print("  - baseline_cost_comparison.png")
    print("  - rule_baseline_day_analysis.png")
    print("\nAll baseline comparison data and visualizations are ready!")


if __name__ == "__main__":
    main()
