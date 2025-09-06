import gymnasium as gym
import numpy as np
from gymnasium import spaces
import math


class SmartHomeEnergyEnv(gym.Env):
    """
    Custom Gymnasium environment for smart home energy management.
    
    The environment simulates a household with:
    - Battery storage system
    - Variable electricity load
    - Optional solar generation
    - Time-varying electricity prices
    
    The goal is to minimize electricity costs while managing battery usage.
    """
    
    metadata = {"render_modes": ["human"], "render_fps": 1}
    
    def __init__(self, 
                 battery_capacity=10.0,  # kWh
                 max_charge_rate=3.0,    # kW (max charge/discharge rate)
                 episode_length=24,      # steps (hours in a day)
                 include_solar=True,
                 render_mode=None):
        
        super().__init__()
        
        # Environment parameters
        self.battery_capacity = battery_capacity  # kWh
        self.max_charge_rate = max_charge_rate    # kW
        self.episode_length = episode_length      # steps
        self.include_solar = include_solar
        self.render_mode = render_mode
        
        # State space: [battery_soc, load, solar, price, sin_hour, cos_hour]
        # battery_soc: 0-1 (state of charge)
        # load: 0-5 kW (household demand)
        # solar: 0-4 kW (solar generation, if enabled)
        # price: 0.05-0.30 $/kWh (electricity price)
        # sin_hour, cos_hour: -1 to 1 (time features)
        obs_low = np.array([0.0, 0.0, 0.0, 0.05, -1.0, -1.0], dtype=np.float32)
        obs_high = np.array([1.0, 5.0, 4.0, 0.30, 1.0, 1.0], dtype=np.float32)
        
        if not include_solar:
            obs_low = obs_low[[0, 1, 3, 4, 5]]  # Remove solar component
            obs_high = obs_high[[0, 1, 3, 4, 5]]
        
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)
        
        # Action space: continuous battery control [-1, 1]
        # -1 = max discharge, 0 = idle, +1 = max charge
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        
        # Initialize state variables
        self.reset()
    
    def _generate_load_profile(self):
        """Generate realistic household load profile for 24 hours."""
        hours = np.arange(24)
        
        # Base load with daily pattern (higher during day/evening)
        base_load = 1.0 + 0.5 * np.sin((hours - 6) * 2 * np.pi / 24)
        
        # Evening peak (6-10 PM)
        evening_peak = 1.5 * np.exp(-((hours - 20) ** 2) / (2 * 2**2))
        
        # Morning peak (7-9 AM)
        morning_peak = 0.8 * np.exp(-((hours - 8) ** 2) / (2 * 1**2))
        
        # Add some random variation
        noise = np.random.normal(0, 0.2, 24)
        
        load_profile = base_load + evening_peak + morning_peak + noise
        load_profile = np.clip(load_profile, 0.2, 5.0)  # Ensure realistic bounds
        
        return load_profile
    
    def _generate_solar_profile(self):
        """Generate realistic solar generation profile for 24 hours."""
        if not self.include_solar:
            return np.zeros(24)
        
        hours = np.arange(24)
        
        # Solar generation (6 AM to 6 PM with peak at noon)
        solar = np.zeros(24)
        daylight_hours = (hours >= 6) & (hours <= 18)
        
        # Sinusoidal pattern during daylight
        solar[daylight_hours] = 3.0 * np.sin((hours[daylight_hours] - 6) * np.pi / 12)
        
        # Add cloud variation
        cloud_factor = 0.8 + 0.3 * np.random.random(24)
        solar = solar * cloud_factor
        
        solar = np.clip(solar, 0.0, 4.0)
        
        return solar
    
    def _generate_price_profile(self):
        """Generate time-varying electricity prices for 24 hours."""
        hours = np.arange(24)
        
        # Base price
        base_price = 0.12
        
        # Peak pricing (evening hours 6-10 PM)
        peak_multiplier = 1.0 + 1.5 * np.exp(-((hours - 20) ** 2) / (2 * 2**2))
        
        # Off-peak discount (night hours 11 PM - 6 AM)
        night_hours = (hours <= 6) | (hours >= 23)
        peak_multiplier[night_hours] *= 0.6
        
        # Weekend/weekday variation (simplified - assume random)
        day_variation = 0.9 + 0.2 * np.random.random()
        
        prices = base_price * peak_multiplier * day_variation
        prices = np.clip(prices, 0.05, 0.30)
        
        return prices
    
    def reset(self, seed=None, options=None):
        """Reset the environment to initial state."""
        super().reset(seed=seed)
        
        if seed is not None:
            np.random.seed(seed)
        
        # Initialize episode
        self.current_step = 0
        self.battery_soc = 0.5  # Start with 50% charge
        
        # Generate profiles for the episode
        self.load_profile = self._generate_load_profile()
        self.solar_profile = self._generate_solar_profile()
        self.price_profile = self._generate_price_profile()
        
        # Initialize tracking variables
        self.total_cost = 0.0
        self.total_battery_usage = 0.0
        
        # Get initial observation
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action):
        """Execute one step in the environment."""
        # Ensure action is in valid range
        action = np.clip(action, -1.0, 1.0)[0]
        
        # Current state
        current_load = self.load_profile[self.current_step]
        current_solar = self.solar_profile[self.current_step]
        current_price = self.price_profile[self.current_step]
        
        # Calculate battery action (kW)
        battery_power = action * self.max_charge_rate  # Positive = charge, Negative = discharge
        
        # Apply battery constraints
        if battery_power > 0:  # Charging
            max_charge = (1.0 - self.battery_soc) * self.battery_capacity
            battery_power = min(battery_power, max_charge)
        else:  # Discharging
            max_discharge = self.battery_soc * self.battery_capacity
            battery_power = max(battery_power, -max_discharge)
        
        # Update battery state of charge
        self.battery_soc += battery_power / self.battery_capacity
        self.battery_soc = np.clip(self.battery_soc, 0.0, 1.0)
        
        # Calculate net power flow
        net_load = current_load - current_solar  # Net demand after solar
        grid_power = net_load + battery_power     # Power from/to grid
        
        # Calculate costs and penalties
        electricity_cost = max(0, grid_power) * current_price  # Only pay for power drawn from grid
        battery_penalty = 0.01 * abs(battery_power)  # Small penalty for battery usage
        
        # Reward is negative cost (we want to minimize cost)
        reward = -(electricity_cost + battery_penalty)
        
        # Update tracking
        self.total_cost += electricity_cost
        self.total_battery_usage += abs(battery_power)
        
        # Move to next step
        self.current_step += 1
        
        # Check if episode is done
        terminated = self.current_step >= self.episode_length
        truncated = False
        
        # Get next observation
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, reward, terminated, truncated, info
    
    def _get_observation(self):
        """Get current observation."""
        if self.current_step >= self.episode_length:
            # Episode is done, return final state
            current_load = self.load_profile[-1]
            current_solar = self.solar_profile[-1] if self.include_solar else 0.0
            current_price = self.price_profile[-1]
            hour = 23
        else:
            current_load = self.load_profile[self.current_step]
            current_solar = self.solar_profile[self.current_step] if self.include_solar else 0.0
            current_price = self.price_profile[self.current_step]
            hour = self.current_step
        
        # Time features (cyclical encoding)
        sin_hour = math.sin(2 * math.pi * hour / 24)
        cos_hour = math.cos(2 * math.pi * hour / 24)
        
        if self.include_solar:
            obs = np.array([
                self.battery_soc,
                current_load,
                current_solar,
                current_price,
                sin_hour,
                cos_hour
            ], dtype=np.float32)
        else:
            obs = np.array([
                self.battery_soc,
                current_load,
                current_price,
                sin_hour,
                cos_hour
            ], dtype=np.float32)
        
        return obs
    
    def _get_info(self):
        """Get additional information about the current state."""
        return {
            "step": self.current_step,
            "battery_soc": self.battery_soc,
            "total_cost": self.total_cost,
            "total_battery_usage": self.total_battery_usage,
            "hour": self.current_step % 24
        }
    
    def render(self):
        """Render the environment (optional)."""
        if self.render_mode == "human":
            print(f"Step: {self.current_step:2d}, "
                  f"Battery SOC: {self.battery_soc:.2f}, "
                  f"Total Cost: ${self.total_cost:.2f}")
    
    def close(self):
        """Clean up resources."""
        pass


# Example usage and testing
if __name__ == "__main__":
    # Create environment
    env = SmartHomeEnergyEnv(render_mode="human")
    
    print("Smart Home Energy Management Environment")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    print()
    
    # Test random policy
    obs, info = env.reset(seed=42)
    total_reward = 0
    
    for step in range(24):
        # Random action
        action = env.action_space.sample()
        
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        env.render()
        
        if terminated or truncated:
            break
    
    print(f"\nEpisode finished!")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Total cost: ${info['total_cost']:.2f}")
    print(f"Total battery usage: {info['total_battery_usage']:.2f} kWh")
    
    env.close()
