"""
Rule-based Baseline Implementation for SmartHomeEnv

This script implements a simple rule-based baseline policy and compares it
with the trained PPO agent and a no-battery scenario.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from smart_home_env import SmartHomeEnergyEnv
import os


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


def run_baseline(env_class, policy, policy_name, episodes=30, seed_start=42):
    """
    Run baseline policy for a given number of episodes.
    
    Args:
        env_class: Environment class to instantiate
        policy: Policy object with predict method
        policy_name: Name of the policy for logging
        episodes: Number of episodes to run
        seed_start: Starting seed for reproducibility
    
    Returns:
        pandas.DataFrame: Results with per-step values
    """
    print(f"Running {policy_name} for {episodes} episodes...")
    
    results = []
    
    for episode in range(episodes):
        if (episode + 1) % 10 == 0:
            print(f"  Episode {episode + 1}/{episodes}")
        
        # Create environment
        env = env_class()
        obs, info = env.reset(seed=seed_start + episode)
        
        cumulative_cost = 0
        
        for step in range(24):  # 24 hours per day
            # Get action from policy
            action, _ = policy.predict(obs, deterministic=True)
            
            # Store current state information
            current_load = env.load_profile[env.current_step]
            current_solar = env.solar_profile[env.current_step]
            current_price = env.price_profile[env.current_step]
            current_soc = info['battery_soc']
            
            # Execute step
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Calculate power flows and costs
            battery_power = action[0] * env.max_charge_rate
            net_load = current_load - current_solar
            grid_power = net_load + battery_power
            step_cost = max(0, grid_power) * current_price
            cumulative_cost += step_cost
            
            # Log step data
            step_data = {
                'episode': episode,
                'step': step,
                'hour': step,
                'battery_soc': current_soc,
                'load_demand': current_load,
                'solar_generation': current_solar,
                'grid_power': grid_power,
                'battery_power': battery_power,
                'electricity_price': current_price,
                'step_reward': reward,
                'step_cost': step_cost,
                'cumulative_cost': cumulative_cost,
                'action': action[0],
                'policy': policy_name,
                'net_load': net_load
            }
            
            results.append(step_data)
            
            if terminated or truncated:
                break
        
        env.close()
    
    print(f"  ✓ Completed {policy_name} evaluation")
    return pd.DataFrame(results)


def load_ppo_results(episodes=30):
    """
    Load or generate PPO results for comparison.
    
    Args:
        episodes: Number of episodes to evaluate
    
    Returns:
        pandas.DataFrame: PPO results
    """
    # Check if we have existing PPO results
    if os.path.exists("detailed_evaluation_results.csv"):
        print("Loading existing PPO results...")
        full_df = pd.read_csv("detailed_evaluation_results.csv")
        ppo_df = full_df[full_df['policy'] == 'ppo'].copy()
        
        # Filter to the number of episodes we want
        if episodes <= ppo_df['episode'].nunique():
            ppo_df = ppo_df[ppo_df['episode'] < episodes].copy()
            print(f"✓ Loaded PPO results for {episodes} episodes")
            return ppo_df
    
    # If no existing results or insufficient episodes, generate new ones
    print("Generating new PPO results...")
    model_path = "smart_home_ppo_final.zip"
    
    if not os.path.exists(model_path):
        print(f"Error: PPO model {model_path} not found!")
        return pd.DataFrame()
    
    ppo_model = PPO.load(model_path)
    return run_baseline(SmartHomeEnergyEnv, ppo_model, "ppo", episodes)


def compute_statistics(df):
    """
    Compute statistics for each policy.
    
    Args:
        df: DataFrame with evaluation results
    
    Returns:
        dict: Statistics for each policy
    """
    stats = {}
    
    for policy in df['policy'].unique():
        policy_data = df[df['policy'] == policy]
        
        # Daily statistics
        daily_costs = policy_data.groupby('episode')['step_cost'].sum()
        
        stats[policy] = {
            'avg_daily_cost': daily_costs.mean(),
            'std_daily_cost': daily_costs.std(),
            'total_cost': daily_costs.sum(),
            'min_daily_cost': daily_costs.min(),
            'max_daily_cost': daily_costs.max(),
            'episodes': len(daily_costs)
        }
    
    return stats


def plot_baseline_day_analysis(df, policy_name, episode_num=0, save_path=None):
    """
    Plot detailed analysis for one day under the baseline policy.
    
    Args:
        df: DataFrame with results
        policy_name: Name of the policy to plot
        episode_num: Episode number to analyze
        save_path: Path to save the plot
    """
    # Filter data for specific episode and policy
    day_data = df[(df['episode'] == episode_num) & (df['policy'] == policy_name)].copy()
    
    if day_data.empty:
        print(f"No data found for episode {episode_num}, policy {policy_name}")
        return
    
    # Create the plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'{policy_name.upper()} Policy - Day {episode_num + 1} Analysis', 
                 fontsize=16, fontweight='bold')
    
    hours = day_data['hour']
    
    # Plot 1: Battery SOC and Actions
    ax1 = axes[0, 0]
    ax1_twin = ax1.twinx()
    
    line1 = ax1.plot(hours, day_data['battery_soc'], 'b-', linewidth=3, label='Battery SOC')
    ax1.set_ylabel('Battery SOC', color='b', fontweight='bold')
    ax1.set_ylim(0, 1)
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.grid(True, alpha=0.3)
    
    line2 = ax1_twin.plot(hours, day_data['action'], 'r-', linewidth=2, label='Control Action')
    ax1_twin.set_ylabel('Action (Charge/Discharge)', color='r', fontweight='bold')
    ax1_twin.set_ylim(-1, 1)
    ax1_twin.tick_params(axis='y', labelcolor='r')
    ax1_twin.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    
    ax1.set_xlabel('Hour of Day')
    ax1.set_title('Battery SOC and Control Actions')
    ax1.set_xticks(range(0, 24, 3))
    
    # Plot 2: Power Flows
    ax2 = axes[0, 1]
    ax2.plot(hours, day_data['load_demand'], 'orange', linewidth=2, label='Load Demand')
    ax2.plot(hours, day_data['solar_generation'], 'gold', linewidth=2, label='Solar Generation')
    ax2.plot(hours, day_data['grid_power'], 'red', linewidth=2, label='Grid Power')
    ax2.plot(hours, day_data['battery_power'], 'blue', linewidth=2, label='Battery Power')
    ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    
    ax2.set_xlabel('Hour of Day')
    ax2.set_ylabel('Power (kW)')
    ax2.set_title('Power Flows Throughout the Day')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(range(0, 24, 3))
    
    # Plot 3: Electricity Prices and Costs
    ax3 = axes[1, 0]
    ax3_twin = ax3.twinx()
    
    bars = ax3.bar(hours, day_data['step_cost'], alpha=0.7, color='red', label='Hourly Cost')
    ax3.set_ylabel('Cost ($)', color='red', fontweight='bold')
    ax3.tick_params(axis='y', labelcolor='red')
    
    line3 = ax3_twin.plot(hours, day_data['electricity_price'], 'b-', linewidth=3, 
                         marker='o', markersize=4, label='Electricity Price')
    ax3_twin.set_ylabel('Price ($/kWh)', color='blue', fontweight='bold')
    ax3_twin.tick_params(axis='y', labelcolor='blue')
    
    ax3.set_xlabel('Hour of Day')
    ax3.set_title('Electricity Prices and Hourly Costs')
    ax3.grid(True, alpha=0.3)
    ax3.set_xticks(range(0, 24, 3))
    
    # Plot 4: Cumulative Cost
    ax4 = axes[1, 1]
    ax4.plot(hours, day_data['cumulative_cost'], 'green', linewidth=3, 
            marker='s', markersize=4, label='Cumulative Cost')
    ax4.set_ylabel('Cumulative Cost ($)', color='green', fontweight='bold')
    ax4.set_xlabel('Hour of Day')
    ax4.set_title('Cumulative Daily Cost')
    ax4.grid(True, alpha=0.3)
    ax4.set_xticks(range(0, 24, 3))
    
    # Add summary statistics
    total_cost = day_data['cumulative_cost'].iloc[-1]
    final_soc = day_data['battery_soc'].iloc[-1]
    avg_grid_power = day_data['grid_power'].mean()
    
    summary_text = f"""Day {episode_num + 1} Summary:
Total Cost: ${total_cost:.4f}
Final SOC: {final_soc:.3f}
Avg Grid Power: {avg_grid_power:.2f} kW
Policy: {policy_name.upper()}"""
    
    fig.text(0.02, 0.02, summary_text, fontsize=10, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.8))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ {policy_name} day analysis saved to {save_path}")
    
    plt.show()


def plot_cost_comparison(stats, save_path="cost_comparison_chart.png"):
    """
    Create bar chart comparing average daily costs between policies.
    
    Args:
        stats: Dictionary with statistics for each policy
        save_path: Path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Extract data for plotting
    policies = list(stats.keys())
    avg_costs = [stats[policy]['avg_daily_cost'] for policy in policies]
    std_costs = [stats[policy]['std_daily_cost'] for policy in policies]
    total_costs = [stats[policy]['total_cost'] for policy in policies]
    
    # Define colors for different policies
    colors = {'ppo': 'blue', 'rule_baseline': 'green', 'no_battery': 'red'}
    bar_colors = [colors.get(policy, 'gray') for policy in policies]
    
    # Plot 1: Average Daily Cost
    bars1 = ax1.bar(range(len(policies)), avg_costs, yerr=std_costs, 
                    capsize=5, alpha=0.7, color=bar_colors)
    
    ax1.set_xlabel('Policy')
    ax1.set_ylabel('Average Daily Cost ($)')
    ax1.set_title('Average Daily Electricity Cost Comparison')
    ax1.set_xticks(range(len(policies)))
    ax1.set_xticklabels([p.replace('_', ' ').title() for p in policies])
    ax1.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, (bar, avg_val, std_val) in enumerate(zip(bars1, avg_costs, std_costs)):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std_val + 0.01,
                f'${avg_val:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 2: Total Cost for All Episodes
    bars2 = ax2.bar(range(len(policies)), total_costs, alpha=0.7, color=bar_colors)
    
    ax2.set_xlabel('Policy')
    ax2.set_ylabel('Total Cost for All Episodes ($)')
    ax2.set_title('Total Electricity Cost Comparison')
    ax2.set_xticks(range(len(policies)))
    ax2.set_xticklabels([p.replace('_', ' ').title() for p in policies])
    ax2.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, (bar, total_val) in enumerate(zip(bars2, total_costs)):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'${total_val:.2f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"✓ Cost comparison chart saved to {save_path}")


def main():
    """Main function to run baseline comparison analysis."""
    
    print("Rule-Based Baseline Implementation and Comparison")
    print("="*60)
    
    # Configuration
    episodes = 30
    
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
    ppo_df = load_ppo_results(episodes)
    
    # 2. Run rule-based baseline
    rule_df = run_baseline(SmartHomeEnergyEnv, rule_baseline, "rule_baseline", episodes)
    
    # 3. Run no-battery baseline
    no_battery_df = run_baseline(SmartHomeEnergyEnv, no_battery, "no_battery", episodes)
    
    # Combine all results
    all_df = pd.concat([ppo_df, rule_df, no_battery_df], ignore_index=True)
    
    # Save combined results
    all_df.to_csv("baseline_comparison_results.csv", index=False)
    print("✓ Saved combined results to baseline_comparison_results.csv")
    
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
        print(f"  Average daily cost: ${policy_stats['avg_daily_cost']:.4f} ± ${policy_stats['std_daily_cost']:.4f}")
        print(f"  Total cost ({episodes} days): ${policy_stats['total_cost']:.2f}")
        print(f"  Cost range: ${policy_stats['min_daily_cost']:.4f} - ${policy_stats['max_daily_cost']:.4f}")
        print()
    
    # Calculate savings compared to no-battery baseline
    if 'no_battery' in stats:
        no_battery_cost = stats['no_battery']['avg_daily_cost']
        
        print("SAVINGS ANALYSIS (vs No-Battery Baseline):")
        print("-"*50)
        
        for policy in ['ppo', 'rule_baseline']:
            if policy in stats:
                policy_cost = stats[policy]['avg_daily_cost']
                savings = no_battery_cost - policy_cost
                savings_percent = (savings / no_battery_cost) * 100
                
                print(f"{policy.replace('_', ' ').title()}:")
                print(f"  Daily savings: ${savings:.4f}")
                print(f"  Percentage savings: {savings_percent:.2f}%")
                print(f"  Annual savings: ${savings * 365:.2f}")
                print()
    
    # Generate visualizations
    print("-"*40)
    print("Generating visualizations...")
    
    # 1. Plot one day analysis for rule baseline
    plot_baseline_day_analysis(all_df, "rule_baseline", episode_num=0, 
                             save_path="rule_baseline_day_analysis.png")
    
    # 2. Plot cost comparison chart
    plot_cost_comparison(stats, save_path="cost_comparison_chart.png")
    
    print("\n" + "="*60)
    print("BASELINE COMPARISON COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("Generated files:")
    print("  - baseline_comparison_results.csv")
    print("  - rule_baseline_day_analysis.png")
    print("  - cost_comparison_chart.png")
    print("\nAll baseline comparison data and visualizations are ready!")


if __name__ == "__main__":
    main()
