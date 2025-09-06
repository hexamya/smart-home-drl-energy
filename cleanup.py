"""
Cleanup script to remove duplicate and obsolete files after reorganization.
"""

import os
import shutil

def remove_file_if_exists(filepath):
    """Remove file if it exists."""
    if os.path.exists(filepath):
        os.remove(filepath)
        print(f"✓ Removed: {filepath}")
    else:
        print(f"  Not found: {filepath}")

def remove_dir_if_exists(dirpath):
    """Remove directory if it exists."""
    if os.path.exists(dirpath):
        shutil.rmtree(dirpath)
        print(f"✓ Removed directory: {dirpath}")
    else:
        print(f"  Not found: {dirpath}")

def main():
    """Remove duplicate and obsolete files."""
    print("Smart Home DRL Project - Cleanup Script")
    print("="*50)
    print("Removing duplicate and obsolete files...")
    
    # Files that are now replaced by organized versions
    files_to_remove = [
        "train_ppo_smart_home.py",          # Replaced by src/training/train_ppo.py
        "comprehensive_evaluation.py",      # Replaced by src/evaluation/comprehensive_evaluation.py
        "rule_baseline_comparison.py",     # Replaced by src/evaluation/baseline_comparison.py
        "demo.py",                         # Replaced by examples/simple_demo.py
        "minimal_test.py",                 # Replaced by examples/minimal_test.py
        "test_smart_home.py",              # Obsolete (functionality in other scripts)
        "quick_evaluate.py",               # Obsolete (functionality in evaluation scripts)
        "evaluation_analysis_summary.txt", # Generated file, can be regenerated
    ]
    
    print("\nRemoving duplicate script files:")
    for file in files_to_remove:
        remove_file_if_exists(file)
    
    # Remove empty cache directory if it exists
    print("\nRemoving cache directories:")
    remove_dir_if_exists("__pycache__")
    
    # Check for any remaining output files in root
    print("\nChecking for remaining output files in root...")
    root_files = os.listdir(".")
    
    remaining_outputs = [f for f in root_files if f.endswith(('.png', '.csv', '.zip', '.txt')) 
                        and not f.startswith('README') and not f.startswith('requirements')]
    
    if remaining_outputs:
        print("Found remaining output files:")
        for file in remaining_outputs:
            print(f"  - {file}")
        
        response = input("\nMove these to outputs directory? (y/n): ").lower().strip()
        if response == 'y':
            for file in remaining_outputs:
                if file.endswith('.png'):
                    dest = os.path.join("outputs", "images", file)
                elif file.endswith('.csv'):
                    dest = os.path.join("outputs", "data", file)
                elif file.endswith('.zip'):
                    dest = os.path.join("outputs", "models", file)
                else:
                    dest = os.path.join("outputs", file)
                
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                shutil.move(file, dest)
                print(f"✓ Moved {file} to {dest}")
    else:
        print("No remaining output files found in root directory.")
    
    print("\n" + "="*50)
    print("CLEANUP COMPLETED!")
    print("="*50)
    print("Project structure is now organized:")
    print("📁 src/          - Source code")
    print("📁 examples/     - Example scripts") 
    print("📁 outputs/      - All generated outputs")
    print("📄 run.py        - Main execution script")
    print("📄 README_new.md - Updated documentation")
    
    print("\nTo use the organized project:")
    print("1. Use 'python run.py --help' for available commands")
    print("2. Run 'python run.py --full' for complete pipeline")
    print("3. Check examples/ for basic usage demos")

if __name__ == "__main__":
    main()
