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
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    gamma: float = 0.99
    total_timesteps: int = 200000
    n_envs: int = 4
    eval_freq: int = 10000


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
    
    env_config: EnvironmentConfig = EnvironmentConfig()
    training_config: TrainingConfig = TrainingConfig()
    eval_config: EvaluationConfig = EvaluationConfig()


def load_config(config_path: str) -> ProjectConfig:
    """Load configuration from JSON file."""
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
        
        # Convert nested dictionaries to dataclasses
        if 'env_config' in config_dict:
            config_dict['env_config'] = EnvironmentConfig(**config_dict['env_config'])
        if 'training_config' in config_dict:
            config_dict['training_config'] = TrainingConfig(**config_dict['training_config'])
        if 'eval_config' in config_dict:
            config_dict['eval_config'] = EvaluationConfig(**config_dict['eval_config'])
        
        return ProjectConfig(**config_dict)
    else:
        return ProjectConfig()


def save_config(config: ProjectConfig, config_path: str):
    """Save configuration to JSON file."""
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    
    with open(config_path, 'w') as f:
        json.dump(asdict(config), f, indent=2)
    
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
