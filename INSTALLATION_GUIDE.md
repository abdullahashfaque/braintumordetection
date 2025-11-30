# Installation Guide - Windows Long Path Issue

## Problem
TensorFlow installation fails due to Windows Long Path support not being enabled. The error message indicates:
```
ERROR: Could not install packages due to an OSError: [Errno 2] No such file or directory
HINT: This error might have occurred since this system does not have Windows Long Path support enabled.
```

## Solution Options

### Option 1: Enable Windows Long Path Support (Recommended - Requires Admin)

1. **Open Registry Editor** (Run as Administrator):
   - Press `Win + R`, type `regedit`, press Enter
   - Navigate to: `HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Control\FileSystem`
   - Find `LongPathsEnabled` (or create it if it doesn't exist)
   - Set its value to `1` (DWORD)
   - Restart your computer

2. **Or use Group Policy** (Windows 10 Pro/Enterprise):
   - Press `Win + R`, type `gpedit.msc`, press Enter
   - Navigate to: Computer Configuration > Administrative Templates > System > Filesystem
   - Enable "Enable Win32 long paths"
   - Restart your computer

3. **After enabling, install dependencies:**
   ```powershell
   python -m pip install -r requirements.txt --user
   ```

### Option 2: Use Virtual Environment in Short Path (No Admin Required)

1. **Create virtual environment in a short path:**
   ```powershell
   python -m venv C:\venv_brain
   ```

2. **Activate the virtual environment:**
   ```powershell
   C:\venv_brain\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Run the prediction script:**
   ```powershell
   python predict.py yes/Y1.jpg
   ```

### Option 3: Install Packages Individually (Workaround)

If the above don't work, try installing packages one by one:

```powershell
# Essential packages for predict.py
python -m pip install opencv-python --user
python -m pip install tensorflow-cpu --user  # Lighter version, shorter paths
python -m pip install numpy scikit-learn imutils --user
```

**Note:** `tensorflow-cpu` is a CPU-only version that may have shorter file paths.

### Option 4: Use Conda (Alternative)

If you have Anaconda/Miniconda installed:

```powershell
conda create -n brain_tumor python=3.11
conda activate brain_tumor
conda install tensorflow opencv numpy scikit-learn matplotlib
pip install imutils
```

## Quick Test

After installation, test if it works:

```powershell
python -c "import cv2; import tensorflow as tf; print('Success!')"
```

Then run:
```powershell
python predict.py yes/Y1.jpg
```

## Current Status

✅ **opencv-python** - Already installed
❌ **tensorflow** - Installation blocked by long path issue
✅ **numpy, scikit-learn, imutils** - Already installed

## Next Steps

Choose one of the options above based on your system permissions:
- **Have admin rights?** → Use Option 1 (Enable Long Path Support)
- **No admin rights?** → Use Option 2 (Virtual Environment in short path)
- **Want simpler solution?** → Use Option 3 (tensorflow-cpu) or Option 4 (Conda)


