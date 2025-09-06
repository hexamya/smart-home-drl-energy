"""
Minimal test script for the Smart Home Energy Management Environment.
This script only requires gymnasium and numpy.
"""

import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

try:
    from environment.smart_home_env import SmartHomeEnergyEnv
    import numpy as np
    
    def minimal_test():
        """Test basic environment functionality."""
        print("Smart Home Energy Management Environment - Minimal Test")
        print("=" * 60)
        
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
        
        # Test basic functionality
        obs, info = env.reset(seed=42)
        print("Initial observation shape:", obs.shape)
        print("Initial observation:", obs)
        print("Initial info:", info)
        print()
        
        # Run a few steps
        print("Running 5 steps with random actions:")
        total_reward = 0
        
        for step in range(5):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            
            print(f"Step {step + 1}:")
            print(f"  Action: {action}")
            print(f"  Reward: {reward:.4f}")
            print(f"  Battery SOC: {info['battery_soc']:.2f}")
            print(f"  Terminated: {terminated}, Truncated: {truncated}")
            print()
            
            if terminated or truncated:
                break
        
        print(f"Test completed successfully!")
        print(f"Total reward: {total_reward:.4f}")
        env.close()
        return True
        
    if __name__ == "__main__":
        success = minimal_test()
        if success:
            print("\n✓ All tests passed! Environment is working correctly.")
        else:
            print("\n✗ Tests failed!")
            
except ImportError as e:
    print(f"Import error: {e}")
    print("Please install the required packages:")
    print("pip install gymnasium numpy")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
