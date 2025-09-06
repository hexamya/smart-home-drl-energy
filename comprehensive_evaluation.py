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
from smart_home_env import SmartHomeEnergyEnv
import os
import seaborn as sns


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


def run_evaluation_episodes(model_path, num_episodes=30, baseline_comparison=True):
    """
    Run comprehensive evaluation with detailed logging.
    
    Args:
        model_path: Path to trained PPO model
        num_episodes: Number of episodes to evaluate
        baseline_comparison: Whether to also evaluate baseline policies
    
    Returns:
        Dictionary containing all evaluation results
    """
    print(f"Starting comprehensive evaluation for {num_episodes} episodes...")
    
    # Load trained model
    ppo_model = PPO.load(model_path)
    print(f"✓ Loaded PPO model from {model_path}")
    
    # Initialize baseline policies
    baseline_time = BaselinePolicy("time_based")
    baseline_price = BaselinePolicy("price_based")
    baseline_random = BaselinePolicy("random")
    
    # Results storage
    results = {
        'ppo': [],
        'baseline_time': [],
        'baseline_price': [],
        'baseline_random': []
    }
    
    policies = {
        'ppo': ppo_model,
        'baseline_time': baseline_time,
        'baseline_price': baseline_price,
        'baseline_random': baseline_random
    }
    
    # Run evaluation for each policy
    for policy_name, policy in policies.items():
        if policy_name != 'ppo' and not baseline_comparison:
            continue
            
        print(f"\nEvaluating {policy_name}...")
        episode_data = []
        
        for episode in range(num_episodes):
            if (episode + 1) % 10 == 0:
                print(f"  Episode {episode + 1}/{num_episodes}")
            
            # Create environment
            env = SmartHomeEnergyEnv()
            obs, info = env.reset(seed=42 + episode)
            
            episode_log = []
            cumulative_cost = 0
            
            for step in range(24):  # 24 hours per day
                # Get action from policy
                if policy_name == 'ppo':
                    action, _ = policy.predict(obs, deterministic=True)
                else:
                    action = policy.predict(obs, step)
                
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
                    'datetime': datetime(2025, 1, 1) + timedelta(days=episode, hours=step),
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
                    'policy': policy_name
                }
                
                episode_log.append(step_data)
                
                if terminated or truncated:
                    break
            
            episode_data.extend(episode_log)
            env.close()
        
        results[policy_name] = episode_data
        print(f"  ✓ Completed {policy_name} evaluation")
    
    return results


def create_comprehensive_dataframe(results):
    """Convert results to pandas DataFrame for analysis."""
    all_data = []
    
    for policy_name, episodes in results.items():
        if episodes:  # Check if data exists
            all_data.extend(episodes)
    
    df = pd.DataFrame(all_data)
    
    # Add derived metrics
    if not df.empty:
        df['net_load'] = df['load_demand'] - df['solar_generation']
        df['day'] = df['episode']
        df['time_of_day'] = df['hour']
        
        # Calculate daily aggregates
        daily_stats = df.groupby(['episode', 'policy']).agg({
            'cumulative_cost': 'last',
            'step_cost': 'sum',
            'battery_soc': ['first', 'last'],
            'grid_power': 'mean',
            'step_reward': 'sum'
        }).reset_index()
        
        daily_stats.columns = ['episode', 'policy', 'final_cumulative_cost', 'total_daily_cost', 
                              'initial_soc', 'final_soc', 'avg_grid_power', 'total_reward']
        
        return df, daily_stats
    
    return pd.DataFrame(), pd.DataFrame()


def plot_sample_day_analysis(df, episode_num=0, save_path="sample_day_analysis.png"):
    """Create detailed time-series plot for a sample day."""
    
    # Filter data for specific episode and PPO policy
    day_data = df[(df['episode'] == episode_num) & (df['policy'] == 'ppo')].copy()
    
    if day_data.empty:
        print(f"No data found for episode {episode_num}")
        return
    
    # Create the plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'Smart Home Energy Management - Day {episode_num + 1} Analysis (PPO Agent)', 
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
    
    # Plot 4: Cumulative Cost and Rewards
    ax4 = axes[1, 1]
    ax4_twin = ax4.twinx()
    
    line4 = ax4.plot(hours, day_data['cumulative_cost'], 'green', linewidth=3, 
                    marker='s', markersize=4, label='Cumulative Cost')
    ax4.set_ylabel('Cumulative Cost ($)', color='green', fontweight='bold')
    ax4.tick_params(axis='y', labelcolor='green')
    
    line5 = ax4_twin.plot(hours, day_data['step_reward'], 'purple', linewidth=2, 
                         marker='^', markersize=4, label='Step Reward')
    ax4_twin.set_ylabel('Step Reward', color='purple', fontweight='bold')
    ax4_twin.tick_params(axis='y', labelcolor='purple')
    ax4_twin.axhline(y=0, color='purple', linestyle='--', alpha=0.5)
    
    ax4.set_xlabel('Hour of Day')
    ax4.set_title('Cumulative Cost and Step Rewards')
    ax4.grid(True, alpha=0.3)
    ax4.set_xticks(range(0, 24, 3))
    
    # Add summary statistics
    total_cost = day_data['cumulative_cost'].iloc[-1]
    total_reward = day_data['step_reward'].sum()
    final_soc = day_data['battery_soc'].iloc[-1]
    avg_grid_power = day_data['grid_power'].mean()
    
    summary_text = f"""Day {episode_num + 1} Summary:
Total Cost: ${total_cost:.4f}
Total Reward: {total_reward:.2f}
Final SOC: {final_soc:.3f}
Avg Grid Power: {avg_grid_power:.2f} kW"""
    
    fig.text(0.02, 0.02, summary_text, fontsize=10, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"✓ Sample day analysis saved to {save_path}")


def plot_cumulative_cost_comparison(daily_stats, save_path="cumulative_cost_comparison.png"):
    """Plot cumulative cost vs episode for all policies."""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Individual episode costs
    policies = daily_stats['policy'].unique()
    colors = {'ppo': 'blue', 'baseline_time': 'red', 'baseline_price': 'green', 'baseline_random': 'orange'}
    
    for policy in policies:
        policy_data = daily_stats[daily_stats['policy'] == policy]
        ax1.plot(policy_data['episode'], policy_data['total_daily_cost'], 
                marker='o', linewidth=2, alpha=0.7, label=policy.replace('_', ' ').title(),
                color=colors.get(policy, 'gray'))
    
    ax1.set_xlabel('Episode (Day)')
    ax1.set_ylabel('Daily Cost ($)')
    ax1.set_title('Daily Electricity Cost Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Running average costs
    for policy in policies:
        policy_data = daily_stats[daily_stats['policy'] == policy].copy()
        policy_data['running_avg'] = policy_data['total_daily_cost'].expanding().mean()
        ax2.plot(policy_data['episode'], policy_data['running_avg'], 
                linewidth=3, label=policy.replace('_', ' ').title(),
                color=colors.get(policy, 'gray'))
    
    ax2.set_xlabel('Episode (Day)')
    ax2.set_ylabel('Running Average Daily Cost ($)')
    ax2.set_title('Running Average Daily Cost')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"✓ Cumulative cost comparison saved to {save_path}")


def plot_policy_comparison(daily_stats, save_path="policy_comparison.png"):
    """Create comprehensive comparison between policies."""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Policy Performance Comparison', fontsize=16, fontweight='bold')
    
    # Plot 1: Average daily cost comparison (bar chart)
    ax1 = axes[0, 0]
    avg_costs = daily_stats.groupby('policy')['total_daily_cost'].agg(['mean', 'std']).reset_index()
    
    bars = ax1.bar(range(len(avg_costs)), avg_costs['mean'], 
                   yerr=avg_costs['std'], capsize=5, alpha=0.7,
                   color=['blue', 'red', 'green', 'orange'])
    
    ax1.set_xlabel('Policy')
    ax1.set_ylabel('Average Daily Cost ($)')
    ax1.set_title('Average Daily Cost by Policy')
    ax1.set_xticks(range(len(avg_costs)))
    ax1.set_xticklabels([p.replace('_', ' ').title() for p in avg_costs['policy']])
    ax1.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, (bar, mean_val, std_val) in enumerate(zip(bars, avg_costs['mean'], avg_costs['std'])):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std_val + 0.01,
                f'${mean_val:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 2: Cost distribution (violin plot)
    ax2 = axes[0, 1]
    policies_list = []
    costs_list = []
    
    for policy in daily_stats['policy'].unique():
        policy_costs = daily_stats[daily_stats['policy'] == policy]['total_daily_cost']
        policies_list.extend([policy.replace('_', ' ').title()] * len(policy_costs))
        costs_list.extend(policy_costs)
    
    comparison_df = pd.DataFrame({'Policy': policies_list, 'Cost': costs_list})
    sns.violinplot(data=comparison_df, x='Policy', y='Cost', ax=ax2)
    ax2.set_title('Daily Cost Distribution by Policy')
    ax2.set_ylabel('Daily Cost ($)')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Total reward comparison
    ax3 = axes[1, 0]
    avg_rewards = daily_stats.groupby('policy')['total_reward'].agg(['mean', 'std']).reset_index()
    
    bars3 = ax3.bar(range(len(avg_rewards)), avg_rewards['mean'], 
                    yerr=avg_rewards['std'], capsize=5, alpha=0.7,
                    color=['blue', 'red', 'green', 'orange'])
    
    ax3.set_xlabel('Policy')
    ax3.set_ylabel('Average Daily Reward')
    ax3.set_title('Average Daily Reward by Policy')
    ax3.set_xticks(range(len(avg_rewards)))
    ax3.set_xticklabels([p.replace('_', ' ').title() for p in avg_rewards['policy']])
    ax3.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, (bar, mean_val) in enumerate(zip(bars3, avg_rewards['mean'])):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{mean_val:.2f}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 4: Efficiency metrics
    ax4 = axes[1, 1]
    
    # Calculate efficiency metrics
    efficiency_data = []
    for policy in daily_stats['policy'].unique():
        policy_data = daily_stats[daily_stats['policy'] == policy]
        avg_cost = policy_data['total_daily_cost'].mean()
        cost_std = policy_data['total_daily_cost'].std()
        avg_reward = policy_data['total_reward'].mean()
        
        efficiency_data.append({
            'Policy': policy.replace('_', ' ').title(),
            'Avg_Cost': avg_cost,
            'Cost_Std': cost_std,
            'Avg_Reward': avg_reward,
            'Cost_Efficiency': 1 / avg_cost if avg_cost > 0 else 0,
            'Consistency': 1 / (cost_std + 0.001)  # Add small value to avoid division by zero
        })
    
    efficiency_df = pd.DataFrame(efficiency_data)
    
    x = np.arange(len(efficiency_df))
    width = 0.35
    
    bars1 = ax4.bar(x - width/2, efficiency_df['Cost_Efficiency'], width, 
                    label='Cost Efficiency', alpha=0.7, color='lightblue')
    bars2 = ax4.bar(x + width/2, efficiency_df['Consistency'], width,
                    label='Consistency', alpha=0.7, color='lightcoral')
    
    ax4.set_xlabel('Policy')
    ax4.set_ylabel('Efficiency Score')
    ax4.set_title('Policy Efficiency Metrics')
    ax4.set_xticks(x)
    ax4.set_xticklabels(efficiency_df['Policy'])
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"✓ Policy comparison plots saved to {save_path}")


def generate_summary_statistics(df, daily_stats):
    """Generate and print comprehensive summary statistics."""
    
    print("\n" + "="*80)
    print("COMPREHENSIVE EVALUATION SUMMARY")
    print("="*80)
    
    if df.empty:
        print("No data available for analysis.")
        return
    
    # Overall statistics
    total_episodes = df['episode'].nunique()
    total_policies = df['policy'].nunique()
    
    print(f"Total Episodes Evaluated: {total_episodes}")
    print(f"Total Policies Compared: {total_policies}")
    print(f"Total Data Points: {len(df)}")
    
    print("\n" + "-"*60)
    print("POLICY PERFORMANCE COMPARISON")
    print("-"*60)
    
    for policy in df['policy'].unique():
        policy_data = daily_stats[daily_stats['policy'] == policy]
        
        if not policy_data.empty:
            avg_cost = policy_data['total_daily_cost'].mean()
            std_cost = policy_data['total_daily_cost'].std()
            min_cost = policy_data['total_daily_cost'].min()
            max_cost = policy_data['total_daily_cost'].max()
            avg_reward = policy_data['total_reward'].mean()
            
            print(f"\n{policy.upper().replace('_', ' ')}:")
            print(f"  Average Daily Cost: ${avg_cost:.4f} ± ${std_cost:.4f}")
            print(f"  Cost Range: ${min_cost:.4f} - ${max_cost:.4f}")
            print(f"  Average Daily Reward: {avg_reward:.2f}")
            print(f"  Cost Efficiency Rank: {policy_data['total_daily_cost'].mean():.4f}")
    
    # Calculate savings compared to baselines
    if 'ppo' in daily_stats['policy'].values:
        ppo_avg_cost = daily_stats[daily_stats['policy'] == 'ppo']['total_daily_cost'].mean()
        
        print(f"\n" + "-"*60)
        print("PPO AGENT SAVINGS ANALYSIS")
        print("-"*60)
        
        for baseline in ['baseline_time', 'baseline_price', 'baseline_random']:
            if baseline in daily_stats['policy'].values:
                baseline_avg_cost = daily_stats[daily_stats['policy'] == baseline]['total_daily_cost'].mean()
                savings = baseline_avg_cost - ppo_avg_cost
                savings_percent = (savings / baseline_avg_cost) * 100
                
                print(f"vs {baseline.replace('_', ' ').title()}:")
                print(f"  Absolute Savings: ${savings:.4f} per day")
                print(f"  Percentage Savings: {savings_percent:.2f}%")
                print(f"  Annual Savings: ${savings * 365:.2f}")
    
    print("\n" + "="*80)


def main():
    """Main function to run comprehensive evaluation."""
    
    print("Starting Comprehensive PPO Model Evaluation")
    print("="*60)
    
    # Configuration
    model_path = "smart_home_ppo_final.zip"
    num_episodes = 30  # 30 days of evaluation
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"Error: Model file {model_path} not found!")
        print("Please ensure the training has completed and the model is saved.")
        return
    
    # Run evaluation
    print(f"Running evaluation for {num_episodes} episodes...")
    results = run_evaluation_episodes(model_path, num_episodes, baseline_comparison=True)
    
    # Create DataFrame
    print("\nProcessing results into DataFrame...")
    df, daily_stats = create_comprehensive_dataframe(results)
    
    if df.empty:
        print("No data generated. Evaluation failed.")
        return
    
    print(f"✓ Generated DataFrame with {len(df)} rows and {len(df.columns)} columns")
    
    # Save raw data
    df.to_csv("detailed_evaluation_results.csv", index=False)
    daily_stats.to_csv("daily_summary_statistics.csv", index=False)
    print("✓ Saved raw data to CSV files")
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    
    # 1. Sample day analysis
    plot_sample_day_analysis(df, episode_num=0, save_path="sample_day_analysis.png")
    
    # 2. Cumulative cost comparison
    plot_cumulative_cost_comparison(daily_stats, save_path="cumulative_cost_comparison.png")
    
    # 3. Policy comparison
    plot_policy_comparison(daily_stats, save_path="policy_comparison.png")
    
    # 4. Generate summary statistics
    generate_summary_statistics(df, daily_stats)
    
    print("\n" + "="*60)
    print("COMPREHENSIVE EVALUATION COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("Generated files:")
    print("  - detailed_evaluation_results.csv")
    print("  - daily_summary_statistics.csv")
    print("  - sample_day_analysis.png")
    print("  - cumulative_cost_comparison.png")
    print("  - policy_comparison.png")
    print("\nAll evaluation data and visualizations are ready for analysis!")


if __name__ == "__main__":
    main()
