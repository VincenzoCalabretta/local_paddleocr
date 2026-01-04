#!/usr/bin/env python3
"""
Backup a Python virtual environment as a tar archive.
Usage: python backup_env.py [env_path] [output_path]
"""

import os
import sys
import tarfile
from pathlib import Path
from datetime import datetime

def backup_environment(env_path, output_path=None):
    """
    Create a tar.gz backup of a Python virtual environment.
    
    Args:
        env_path: Path to the virtual environment directory
        output_path: Optional output path for the tar file
    """
    env_path = Path(env_path).resolve()
    
    if not env_path.exists():
        print(f"Error: Environment path '{env_path}' does not exist")
        return False
    
    if not env_path.is_dir():
        print(f"Error: '{env_path}' is not a directory")
        return False
    
    # Generate output filename if not provided
    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"{env_path.name}_backup_{timestamp}.tar.gz"
    
    output_path = Path(output_path)
    
    print(f"Backing up environment: {env_path}")
    print(f"Output file: {output_path}")
    
    try:
        with tarfile.open(output_path, "w:gz") as tar:
            tar.add(env_path, arcname=env_path.name)
        
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"✓ Backup completed successfully!")
        print(f"  Archive size: {size_mb:.2f} MB")
        return True
        
    except Exception as e:
        print(f"Error creating backup: {e}")
        return False

def main():
    if len(sys.argv) < 2:
        print("Usage: python backup_env.py <env_path> [output_path]")
        print("Example: python backup_env.py ./venv")
        print("Example: python backup_env.py ./venv my_backup.tar.gz")
        sys.exit(1)
    
    env_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None
    
    success = backup_environment(env_path, output_path)
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()
