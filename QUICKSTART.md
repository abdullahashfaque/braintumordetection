# Quick Start Guide

## 🚀 Fastest Way to Get Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Make a Prediction (Using Pre-trained Model)
```bash
# Single image
python predict.py yes/Y1.jpg

# Multiple images in a folder
python predict.py test_images/ --batch
```

That's it! The pre-trained model will analyze the image and tell you if a brain tumor is detected.

---

## 📓 Running the Notebooks

### Option A: Just Evaluate the Model
1. Open Jupyter: `jupyter notebook`
2. Open `Brain Tumor Detection.ipynb`
3. Skip to cell 55 (Load the best model)
4. Run cells 55-66 to see evaluation results

### Option B: Train from Scratch
1. Open Jupyter: `jupyter notebook`
2. Open `Brain Tumor Detection.ipynb`
3. Run all cells (this will take 1-2 hours on CPU)

### Option C: Re-augment Data
1. Open `Data Augmentation.ipynb` and run all cells
2. Then open `Brain Tumor Detection.ipynb` and run all cells

---

## 📊 Model Performance

- **Test Accuracy**: 88.7%
- **F1 Score**: 0.88
- **Best Model**: `models/cnn-parameters-improvement-23-0.91.model`

---

## 🐛 Troubleshooting

**Problem**: `ModuleNotFoundError`  
**Solution**: Run `pip install -r requirements.txt`

**Problem**: `FileNotFoundError: Model not found`  
**Solution**: The model should be in `models/cnn-parameters-improvement-23-0.91.model`. If missing, train it using the notebook.

**Problem**: Path errors on Linux/Mac  
**Solution**: The notebooks have been fixed for cross-platform compatibility. Make sure you're using the latest version.

---

## 📝 Example Usage

### Python Script
```python
from predict import predict

result = predict('path/to/image.jpg')
print(f"Tumor detected: {result['tumor_detected']}")
print(f"Confidence: {result['confidence']*100:.2f}%")
```

### Command Line
```bash
# Predict on a single image
python predict.py yes/Y1.jpg

# Predict on all images in a directory
python predict.py augmented_data/yes/ --batch
```

---

For more details, see [README.md](README.md)

