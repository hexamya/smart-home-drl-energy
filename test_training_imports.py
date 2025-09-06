"""
Test training import step by step
"""

import sys
import os

print("1. Starting import test")

try:
    sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
    print("2. Added src to path")
    
    from environment.smart_home_env import SmartHomeEnergyEnv
    print("3. Environment imported successfully")
    
    from stable_baselines3 import PPO
    print("4. PPO imported successfully")
    
    from stable_baselines3.common.vec_env import DummyVecEnv
    print("5. DummyVecEnv imported successfully")
    
    from stable_baselines3.common.env_util import make_vec_env
    print("6. make_vec_env imported successfully")
    
    from stable_baselines3.common.callbacks import EvalCallback
    print("7. EvalCallback imported successfully")
    
    # Test environment creation
    env = SmartHomeEnergyEnv()
    print("8. Environment created successfully")
    
    # Test vectorized environment creation
    def make_env():
        def _init():
            return SmartHomeEnergyEnv()
        return _init
    
    vec_env = make_vec_env(make_env(), n_envs=1, vec_env_cls=DummyVecEnv)
    print("9. Vectorized environment created successfully")
    
    # Test PPO creation
    model = PPO("MlpPolicy", vec_env, verbose=0)
    print("10. PPO model created successfully")
    
    vec_env.close()
    print("11. All tests passed!")
    
except Exception as e:
    print(f"Error at step: {e}")
    import traceback
    traceback.print_exc()
