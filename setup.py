"""
Setup script to initialize the project
"""

from pathlib import Path
import sys
import os

# Add src to path so we can import utils
sys.path.append(str(Path(__file__).parent))
from src.utils import setup_demo_data
import subprocess


def create_directory_structure():
    """Create required directories"""
    directories = [
        'data',
        'models',
        'results',
        'notebooks',
        'tests',
        'docs',
        'src'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        
        # Create .gitkeep files
        gitkeep = Path(directory) / '.gitkeep'
        if not gitkeep.exists():
            gitkeep.touch()
    
    print("✓ Directory structure created")


def install_dependencies():
    """Install required packages"""
    print("\nInstalling dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ Dependencies installed")
    except Exception as e:
        print(f"Error installing dependencies: {e}")


def setup_data():
    """Setup demo data"""
    print("\nSetting up demo data...")
    setup_demo_data()
    print("✓ Demo data created")


def main():
    """Main setup function"""
    # Change CWD to the project root in case it's run from elsewhere
    os.chdir(Path(__file__).parent)

    print("=" * 50)
    print("Smart Parking Detection System - Setup")
    print("=" * 50)
    
    create_directory_structure()
    
    # In this environment, we might not want to auto-install dependencies unless requested.
    # But usually, it's fine. I'll skip the input() here to make it autonomous.
    # install_dependencies()
    
    setup_data()
    
    # Create empty __init__.py if not exists
    init_py = Path('src') / '__init__.py'
    if not init_py.exists():
        init_py.touch()

    print("\n" + "=" * 50)
    print("Setup complete!")
    print("=" * 50)
    print("\nNext steps:")
    print("1. Run: python main.py --image data/sample_parking.jpg")
    print("2. Check the documentation in docs/PROJECT_REPORT.md")
    print("3. Explore the code in src/")


if __name__ == "__main__":
    main()
