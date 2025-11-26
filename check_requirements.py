#!/usr/bin/env python3
"""
Pre-installation check script
Run this before setup to verify system requirements
"""

import sys
import subprocess
import platform

def check_python_version():
    """Check Python version"""
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher required")
        return False
    print("✅ Python version OK")
    return True

def check_ffmpeg():
    """Check FFmpeg installation"""
    try:
        result = subprocess.run(['ffmpeg', '-version'], 
                              capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            version = result.stdout.split('\n')[0]
            print(f"✅ FFmpeg: {version}")
            return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    
    print("❌ FFmpeg not found")
    print("   Install with:")
    if platform.system() == "Linux":
        print("   sudo apt update && sudo apt install ffmpeg")
    elif platform.system() == "Darwin":
        print("   brew install ffmpeg")
    else:
        print("   Download from https://ffmpeg.org/download.html")
    return False

def check_disk_space():
    """Check available disk space"""
    try:
        import shutil
        total, used, free = shutil.disk_usage("/")
        free_gb = free // (2**30)
        print(f"Free disk space: {free_gb} GB")
        
        if free_gb < 5:
            print("⚠️  Warning: Less than 5GB free space")
            print("   At least 5GB recommended for models")
            return False
        print("✅ Sufficient disk space")
        return True
    except:
        print("⚠️  Could not check disk space")
        return True

def check_gpu():
    """Check GPU availability"""
    try:
        result = subprocess.run(['nvidia-smi'], 
                              capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            # Parse GPU info
            lines = result.stdout.split('\n')
            for line in lines:
                if 'NVIDIA' in line or 'MiB' in line:
                    print(f"✅ GPU: {line.strip()}")
                    break
            return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    
    print("⚠️  No NVIDIA GPU detected")
    print("   Application will use CPU (slower)")
    print("   For GPU support, install CUDA toolkit")
    return True

def check_internet():
    """Check internet connectivity"""
    try:
        import urllib.request
        urllib.request.urlopen('https://www.google.com', timeout=5)
        print("✅ Internet connection OK")
        return True
    except:
        print("⚠️  Internet connection issue")
        print("   Required for downloading models (~3GB)")
        return False

def main():
    print("="*60)
    print("Meeting Summarizer - System Requirements Check")
    print("="*60)
    print()
    
    checks = [
        ("Python Version", check_python_version),
        ("FFmpeg", check_ffmpeg),
        ("Disk Space", check_disk_space),
        ("GPU", check_gpu),
        ("Internet", check_internet),
    ]
    
    results = []
    for name, check_func in checks:
        print(f"\n{name}:")
        results.append(check_func())
    
    print("\n" + "="*60)
    print("Summary:")
    print("="*60)
    
    critical_passed = results[0] and results[1]  # Python and FFmpeg
    
    if critical_passed:
        print("✅ All critical requirements met!")
        print("\nYou can proceed with installation:")
        print("   bash setup.sh")
    else:
        print("❌ Some critical requirements not met")
        print("\nPlease install missing requirements before proceeding")
    
    if not results[3]:  # No GPU
        print("\n⚠️  Note: Without GPU, processing will be slower")
        print("   Consider using a machine with NVIDIA GPU for better performance")
    
    print("\n" + "="*60)

if __name__ == '__main__':
    main()
