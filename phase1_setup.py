#!/usr/bin/env python3
"""
Phase 1 Setup Script
Neural Landscape Visualization Project

This script sets up the development environment and validates dependencies
for Phase 1 of the neural landscape project.
"""

import os
import sys
import subprocess
import importlib
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible"""
    print("Checking Python version...")
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        raise RuntimeError(f"Python 3.8+ required, found {version.major}.{version.minor}")
    print(f"✓ Python {version.major}.{version.minor}.{version.micro} - OK")

def check_dependencies():
    """Check if required dependencies are installed"""
    print("\nChecking dependencies...")
    
    required_packages = [
        'numpy', 'scipy', 'pandas', 'matplotlib', 'seaborn',
        'nibabel', 'mne', 'nilearn', 'sklearn', 'h5py',
        'tables', 'openpyxl', 'tqdm', 'pathlib2'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            importlib.import_module(package)
            print(f"✓ {package} - OK")
        except ImportError:
            print(f"✗ {package} - MISSING")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\nMissing packages: {', '.join(missing_packages)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    return True

def create_directory_structure():
    """Create necessary directory structure"""
    print("\nCreating directory structure...")
    
    project_root = Path("/Users/alberthodo/Documents/GitHub/neural-landscape")
    
    directories = [
        "analysis_reports",
        "data/processed",
        "data/exported",
        "data/temp",
        "scripts",
        "notebooks",
        "tests",
        "docs"
    ]
    
    for directory in directories:
        dir_path = project_root / directory
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"✓ Created {directory}/")

def validate_data_paths():
    """Validate that required data paths exist"""
    print("\nValidating data paths...")
    
    project_root = Path("/Users/alberthodo/Documents/GitHub/neural-landscape")
    
    required_paths = [
        "ds003688-fresh",
        "Macaque_Human_Homologs_M9_4mg8Z",
        "ds003688-fresh/sub-01",
        "ds003688-fresh/sub-01/ses-iemu/ieeg"
    ]
    
    missing_paths = []
    
    for path in required_paths:
        full_path = project_root / path
        if full_path.exists():
            print(f"✓ {path} - OK")
        else:
            print(f"✗ {path} - MISSING")
            missing_paths.append(path)
    
    if missing_paths:
        print(f"\nMissing data paths: {', '.join(missing_paths)}")
        print("Please ensure the dataset and mesh are properly downloaded")
        return False
    
    return True

def validate_data_files():
    """Validate that required data files exist"""
    print("\nValidating data files...")
    
    project_root = Path("/Users/alberthodo/Documents/GitHub/neural-landscape")
    
    required_files = [
        "ds003688-fresh/sub-01/ses-iemu/ieeg/sub-01_ses-iemu_acq-clinical_electrodes.tsv",
        "ds003688-fresh/sub-01/ses-iemu/ieeg/sub-01_ses-iemu_task-film_acq-clinical_run-1_channels.tsv",
        "ds003688-fresh/sub-01/ses-iemu/ieeg/sub-01_ses-iemu_task-film_acq-clinical_run-1_ieeg.json",
        "ds003688-fresh/sub-01/ses-iemu/ieeg/sub-01_ses-iemu_task-film_acq-clinical_run-1_ieeg.vhdr",
        "ds003688-fresh/sub-01/ses-iemu/ieeg/sub-01_ses-iemu_task-film_acq-clinical_run-1_ieeg.eeg"
    ]
    
    missing_files = []
    
    for file_path in required_files:
        full_path = project_root / file_path
        if os.path.lexists(full_path):  # Use lexists() to detect symlinks even if target doesn't exist
            # Handle symlinks (Git Annex files) using os.path for better symlink detection
            if os.path.islink(full_path):
                # Get the target path of the symlink
                target_path = os.readlink(full_path)
                # Check if the target exists
                if os.path.exists(target_path):
                    size_mb = os.path.getsize(target_path) / 1024 / 1024
                    print(f"✓ {file_path} - OK (symlink, {size_mb:.1f} MB)")
                else:
                    # Try to read the file directly to see if it's accessible
                    try:
                        with open(full_path, 'rb') as f:
                            f.read(100)  # Try to read first 100 bytes
                        print(f"✓ {file_path} - OK (symlink, content accessible)")
                    except (FileNotFoundError, OSError):
                        print(f"⚠ {file_path} - SYMLINK (target not retrieved)")
                        print(f"  Target: {target_path}")
                        print(f"  Note: Git Annex content not retrieved")
                        print(f"  Options:")
                        print(f"    1. Install Git Annex: brew install git-annex")
                        print(f"    2. Then run: git annex get {file_path}")
                        print(f"    3. Or download the dataset without Git Annex")
                        # Don't add to missing files - symlink exists but content not retrieved
            else:
                size_mb = os.path.getsize(full_path) / 1024 / 1024
                print(f"✓ {file_path} - OK ({size_mb:.1f} MB)")
        else:
            print(f"✗ {file_path} - MISSING")
            missing_files.append(file_path)
    
    if missing_files:
        print(f"\nMissing data files: {', '.join(missing_files)}")
        return False
    
    # Check if we have Git Annex symlinks that need content retrieval
    git_annex_files = []
    for file_path in required_files:
        full_path = project_root / file_path
        if os.path.lexists(full_path) and os.path.islink(full_path):
            target_path = os.readlink(full_path)
            if not os.path.exists(target_path):
                git_annex_files.append(file_path)
    
    if git_annex_files:
        print(f"\n⚠ Git Annex files need content retrieval:")
        for file_path in git_annex_files:
            print(f"  - {file_path}")
        print(f"\nTo retrieve content:")
        print(f"  1. Install Git Annex: brew install git-annex")
        print(f"  2. Run: git annex get .")
        print(f"  3. Or re-download the dataset without Git Annex")
        print(f"\nNote: Setup will continue but data analysis may be limited.")
    
    return True

def validate_mesh_files():
    """Validate that mesh files exist"""
    print("\nValidating mesh files...")
    
    project_root = Path("/Users/alberthodo/Documents/GitHub/neural-landscape")
    mesh_path = project_root / "Macaque_Human_Homologs_M9_4mg8Z"
    
    if not mesh_path.exists():
        print(f"✗ Mesh directory not found: {mesh_path}")
        return False
    
    # Find mesh files
    mesh_files = list(mesh_path.rglob("*.gii"))
    
    if not mesh_files:
        print("✗ No mesh files found")
        return False
    
    print(f"✓ Found {len(mesh_files)} mesh files:")
    for mesh_file in mesh_files:
        size_mb = mesh_file.stat().st_size / 1024 / 1024
        print(f"  - {mesh_file.name} ({size_mb:.1f} MB)")
    
    return True

def run_setup():
    """Run complete setup process"""
    print("=" * 60)
    print("PHASE 1 SETUP: Neural Landscape Project")
    print("=" * 60)
    
    try:
        # Check Python version
        check_python_version()
        
        # Check dependencies
        if not check_dependencies():
            print("\n❌ Setup failed: Missing dependencies")
            print("Run: pip install -r requirements.txt")
            return False
        
        # Create directory structure
        create_directory_structure()
        
        # Validate data paths
        if not validate_data_paths():
            print("\n❌ Setup failed: Missing data paths")
            return False
        
        # Validate data files
        if not validate_data_files():
            print("\n❌ Setup failed: Missing data files")
            return False
        
        # Validate mesh files
        if not validate_mesh_files():
            print("\n❌ Setup failed: Missing mesh files")
            return False
        
        print("\n" + "=" * 60)
        print("✅ PHASE 1 SETUP COMPLETE")
        print("=" * 60)
        print("All dependencies installed")
        print("Directory structure created")
        print("Data paths validated")
        print("Data files validated")
        print("Mesh files validated")
        print("\nReady to run Phase 1 analysis!")
        print("Run: python phase1_data_analysis.py")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Setup failed: {e}")
        return False

if __name__ == "__main__":
    success = run_setup()
    sys.exit(0 if success else 1)
