"""
Main execution script for Smart Home Energy Management DRL project.

This script provides a unified interface to run different components:
- Training PPO agent
- Comprehensive evaluation
- Baseline comparison
- Quick demonstration
"""

import argparse
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

try:
    from utils.config import ProjectConfig, setup_directories, save_config
    UTILS_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Utils import failed: {e}")
    UTILS_AVAILABLE = False

try:
    from training.train_ppo import train_ppo_agent
    TRAINING_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Training import failed: {e}")
    TRAINING_AVAILABLE = False

try:
    from evaluation.comprehensive_evaluation import main as run_comprehensive_eval
    COMPREHENSIVE_EVAL_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Comprehensive evaluation import failed: {e}")
    COMPREHENSIVE_EVAL_AVAILABLE = False

try:
    from evaluation.baseline_comparison import main as run_baseline_comparison
    BASELINE_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Baseline comparison import failed: {e}")
    BASELINE_AVAILABLE = False


def setup_project():
    """Initialize project structure and configuration."""
    print("Setting up Smart Home Energy Management DRL project...")
    
    # Create default configuration
    config = ProjectConfig()
    
    # Setup directories
    setup_directories(config)
    
    # Save default configuration
    config_path = os.path.join(config.output_dir, "config.json")
    save_config(config, config_path)
    
    print("✓ Project setup complete!")
    return config


def train(config):
    """Run training."""
    print("\n" + "="*60)
    print("TRAINING PHASE")
    print("="*60)
    
    sys.path.append('src')
    from training.train_ppo import train_ppo_agent
    
    try:
        model_path = train_ppo_agent(output_dir=config.output_dir)
        print(f"✓ Training completed successfully!")
        print(f"✓ Model saved to: {model_path}")
        return True
    except Exception as e:
        print(f"✗ Training failed: {e}")
        return False


def evaluate(config):
    """Run comprehensive evaluation."""
    print("\n" + "="*60)
    print("EVALUATION PHASE")
    print("="*60)
    
    try:
        run_comprehensive_eval(output_dir=config.output_dir)
        print("✓ Evaluation completed successfully!")
        return True
    except Exception as e:
        print(f"✗ Evaluation failed: {e}")
        return False


def baseline(config):
    """Run baseline comparison."""
    print("\n" + "="*60)
    print("BASELINE COMPARISON PHASE")
    print("="*60)
    
    try:
        run_baseline_comparison(output_dir=config.output_dir)
        print("✓ Baseline comparison completed successfully!")
        return True
    except Exception as e:
        print(f"✗ Baseline comparison failed: {e}")
        return False


def quick_demo():
    """Run a quick demonstration."""
    print("\n" + "="*60)
    print("QUICK DEMONSTRATION")
    print("="*60)
    
    try:
        # Import and run simple demo
        sys.path.append('examples')
        from simple_demo import simple_demo
        simple_demo()
        print("✓ Demo completed successfully!")
        return True
    except Exception as e:
        print(f"✗ Demo failed: {e}")
        return False


def full_pipeline(config):
    """Run the complete pipeline: setup, train, evaluate, baseline."""
    print("Running complete Smart Home Energy Management DRL pipeline...")
    
    success = True
    
    # Training
    success &= train(config)
    
    if success:
        # Evaluation
        success &= evaluate(config)
    
    if success:
        # Baseline comparison
        success &= baseline(config)
    
    if success:
        print("\n" + "="*60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"All outputs are available in: {os.path.abspath(config.output_dir)}")
        print("\nGenerated content:")
        print("📁 models/     - Trained PPO models")
        print("📁 data/       - Evaluation results (CSV files)")
        print("📁 images/     - Plots and visualizations")
        print("📁 logs/       - Training and evaluation logs")
    else:
        print("\n" + "="*60)
        print("PIPELINE FAILED!")
        print("="*60)
        print("Please check the error messages above.")
    
    return success


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Smart Home Energy Management DRL Project",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --setup              # Initialize project structure
  python run.py --train              # Train PPO agent
  python run.py --evaluate           # Run comprehensive evaluation
  python run.py --baseline           # Run baseline comparison
  python run.py --demo               # Quick demonstration
  python run.py --full               # Run complete pipeline
  python run.py --clean              # Clean output directory
        """
    )
    
    parser.add_argument('--setup', action='store_true', 
                       help='Initialize project structure and configuration')
    parser.add_argument('--train', action='store_true', 
                       help='Train PPO agent')
    parser.add_argument('--evaluate', action='store_true', 
                       help='Run comprehensive evaluation')
    parser.add_argument('--baseline', action='store_true', 
                       help='Run baseline comparison')
    parser.add_argument('--demo', action='store_true', 
                       help='Run quick demonstration')
    parser.add_argument('--full', action='store_true', 
                       help='Run complete pipeline (setup + train + evaluate + baseline)')
    parser.add_argument('--clean', action='store_true', 
                       help='Clean output directory')
    parser.add_argument('--output-dir', default='outputs', 
                       help='Output directory (default: outputs)')
    
    args = parser.parse_args()
    
    # If no arguments provided, show help
    if not any(vars(args).values()):
        parser.print_help()
        return
    
    # Clean output directory if requested
    if args.clean:
        import shutil
        if os.path.exists(args.output_dir):
            shutil.rmtree(args.output_dir)
            print(f"✓ Cleaned output directory: {args.output_dir}")
        return
    
    # Setup configuration
    config = ProjectConfig()
    config.output_dir = args.output_dir
    config.models_dir = os.path.join(args.output_dir, "models")
    config.data_dir = os.path.join(args.output_dir, "data")
    config.images_dir = os.path.join(args.output_dir, "images")
    config.logs_dir = os.path.join(args.output_dir, "logs")
    
    # Execute requested actions
    if args.setup or args.full:
        setup_project()
    
    if args.demo:
        quick_demo()
    
    if args.full:
        full_pipeline(config)
    else:
        if args.train:
            train(config)
        
        if args.evaluate:
            evaluate(config)
        
        if args.baseline:
            baseline(config)


if __name__ == "__main__":
    main()
