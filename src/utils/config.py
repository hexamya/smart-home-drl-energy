"""
Configuration management utilities.
"""

import os
import json
from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class EnvironmentConfig:
    """Configuration for SmartHomeEnergyEnv."""
    battery_capacity: float = 10.0
    max_charge_rate: float = 3.0
    episode_length: int = 24
    include_solar: bool = True
    render_mode: Optional[str] = None


@dataclass
class TrainingConfig:
    """Configuration for PPO training."""
    learning_rate: float = 1e-4  # Reduced for more stable learning
    n_steps: int = 4096  # Increased for better trajectory collection
    batch_size: int = 128  # Increased for more stable gradients
    gamma: float = 0.995  # Higher discount for longer-term planning
    total_timesteps: int = 1000000  # Much more training time
    n_envs: int = 8  # More parallel environments for better exploration
    eval_freq: int = 25000  # More frequent evaluation
    # Additional hyperparameters for better performance
    gae_lambda: float = 0.95  # GAE parameter
    clip_range: float = 0.2  # PPO clipping parameter
    ent_coef: float = 0.01  # Entropy coefficient for exploration
    vf_coef: float = 0.5  # Value function coefficient


@dataclass
class EvaluationConfig:
    """Configuration for evaluation."""
    num_episodes: int = 30
    seed_start: int = 42
    include_baselines: bool = True


@dataclass
class ProjectConfig:
    """Overall project configuration."""
    output_dir: str = "outputs"
    models_dir: str = "outputs/models"
    data_dir: str = "outputs/data"
    images_dir: str = "outputs/images"
    logs_dir: str = "outputs/logs"
    
    def __post_init__(self):
        if not hasattr(self, 'env_config'):
            self.env_config = EnvironmentConfig()
        if not hasattr(self, 'training_config'):
            self.training_config = TrainingConfig()
        if not hasattr(self, 'eval_config'):
            self.eval_config = EvaluationConfig()


def load_config(config_path: str) -> ProjectConfig:
    """Load configuration from JSON file."""
    config = ProjectConfig()
    
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
        
        # Update basic fields
        for key, value in config_dict.items():
            if key not in ['env_config', 'training_config', 'eval_config']:
                setattr(config, key, value)
        
        # Convert nested dictionaries to dataclasses
        if 'env_config' in config_dict:
            config.env_config = EnvironmentConfig(**config_dict['env_config'])
        if 'training_config' in config_dict:
            config.training_config = TrainingConfig(**config_dict['training_config'])
        if 'eval_config' in config_dict:
            config.eval_config = EvaluationConfig(**config_dict['eval_config'])
    
    return config


def save_config(config: ProjectConfig, config_path: str):
    """Save configuration to JSON file."""
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    
    # Create a dictionary with all config data
    config_dict = {
        'output_dir': config.output_dir,
        'models_dir': config.models_dir,
        'data_dir': config.data_dir,
        'images_dir': config.images_dir,
        'logs_dir': config.logs_dir,
        'env_config': asdict(config.env_config),
        'training_config': asdict(config.training_config),
        'eval_config': asdict(config.eval_config)
    }
    
    with open(config_path, 'w') as f:
        json.dump(config_dict, f, indent=2)
    
    print(f"✓ Configuration saved to {config_path}")


def setup_directories(config: ProjectConfig):
    """Create all necessary directories."""
    directories = [
        config.output_dir,
        config.models_dir,
        config.data_dir,
        config.images_dir,
        config.logs_dir
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    print(f"✓ Created output directories in {config.output_dir}")


def get_model_path(config: ProjectConfig, model_name: str = "smart_home_ppo_final.zip") -> str:
    """Get the full path to a model file."""
    return os.path.join(config.models_dir, model_name)


def get_data_path(config: ProjectConfig, filename: str) -> str:
    """Get the full path to a data file."""
    return os.path.join(config.data_dir, filename)


def get_image_path(config: ProjectConfig, filename: str) -> str:
    """Get the full path to an image file."""
    return os.path.join(config.images_dir, filename)
