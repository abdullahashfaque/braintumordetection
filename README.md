# Brain-Tumor-Detector
Building a detection model using a convolutional neural network in Tensorflow & Keras.<br>
Used a brain MRI images data founded on Kaggle. You can find it [here](https://www.kaggle.com/navoneel/brain-mri-images-for-brain-tumor-detection).<br>

**About the data:**<br>
The dataset contains 2 folders: yes and no which contains 253 Brain MRI Images. The folder yes contains 155 Brain MRI Images that are tumorous and the folder no contains 98 Brain MRI Images that are non-tumorous.

# Getting Started

## Installation

1. **Clone or download this repository**

2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   
   Or install manually:
   ```bash
   pip install tensorflow opencv-python numpy matplotlib scikit-learn imutils jupyter
   ```

## Quick Start - Using the Pre-trained Model

### 🌐 Option 1: Interactive Web App (Recommended)

The easiest way to use the model is through the Streamlit web interface:

```bash
streamlit run streamlit_app.py
```

This will open an interactive web application in your browser where you can:
- Upload brain MRI images
- View real-time predictions
- See confidence scores and visualizations
- Try example images

See [STREAMLIT_GUIDE.md](STREAMLIT_GUIDE.md) for detailed instructions.

### 💻 Option 2: Command Line Interface

#### Single Image Prediction
```bash
python predict.py <path_to_image>
```

Example:
```bash
python predict.py yes/Y1.jpg
```

#### Batch Prediction (Multiple Images)
```bash
python predict.py <image_directory> --batch
```

Example:
```bash
python predict.py test_images/ --batch
```

The prediction script will:
- Load the best pre-trained model (`cnn-parameters-improvement-23-0.91.model`)
- Preprocess the image (crop brain region, resize, normalize)
- Make a prediction with confidence score
- Display results

## Running the Notebooks

**Note:** sometimes viewing IPython notebooks using GitHub viewer doesn't work as expected, so you can always view them using [nbviewer](https://nbviewer.jupyter.org/).

### Option 1: Use Pre-augmented Data (Recommended)

1. **Start Jupyter Notebook:**
   ```bash
   jupyter notebook
   ```

2. **Open `Brain Tumor Detection.ipynb`**

3. **Run all cells** to train the model from scratch or evaluate the pre-trained model

### Option 2: Re-run Data Augmentation

1. **Open `Data Augmentation.ipynb`** and run all cells to generate augmented data
2. **Then open `Brain Tumor Detection.ipynb`** and run all cells

**Note:** The notebooks have been updated to be cross-platform compatible (Windows, Linux, macOS).

## Data Augmentation:

**Why did I use data augmentation?**

Since this is a small dataset, There wasn't enough examples to train the neural network. Also, data augmentation was useful in taclking the data imbalance issue in the data.<br>

Further explanations are found in the Data Augmentation notebook.

Before data augmentation, the dataset consisted of:<br>
155 positive and 98 negative examples, resulting in 253 example images.

After data augmentation, now the dataset consists of:<br>
1085 positive and 980 examples, resulting in 2065 example images.

**Note:** these 2065 examples contains also the 253 original images. They are found in folder named 'augmented data'.

## Data Preprocessing

For every image, the following preprocessing steps were applied:

1. Crop the part of the image that contains only the brain (which is the most important part of the image).
2. Resize the image to have a shape of (240, 240, 3)=(image_width, image_height, number of channels): because images in the dataset come in different sizes. So, all images should have the same shape to feed it as an input to the neural network.
3. Apply normalization: to scale pixel values to the range 0-1.

## Data Split:

The data was split in the following way:
1. 70% of the data for training.
2. 15% of the data for validation.
3. 15% of the data for testing.

# Neural Network Architecture

This is the architecture that I've built:

![Neural Network Architecture](convnet_architecture.jpg)

**Understanding the architecture:**<br>
Each input x (image) has a shape of (240, 240, 3) and is fed into the neural network. And, it goes through the following layers:<br>

1. A Zero Padding layer with a pool size of (2, 2).
2. A convolutional layer with 32 filters, with a filter size of (7, 7) and a stride equal to 1.
3. A batch normalization layer to normalize pixel values to speed up computation.
4. A ReLU activation layer.
5. A Max Pooling layer with f=4 and s=4.
6. A Max Pooling layer with f=4 and s=4, same as before.
7. A flatten layer in order to flatten the 3-dimensional matrix into a one-dimensional vector.
8. A Dense (output unit) fully connected layer with one neuron with a sigmoid activation (since this is a binary classification task).

**Why this architecture?**<br>

Firstly, I applied transfer learning using a ResNet50 and vgg-16, but these models were too complex to the data size and were overfitting. Of course, you may get good results applying transfer learning with these models using data augmentation. But, I'm using training on a computer with 6th generation Intel i7 CPU and 8 GB memory. So, I had to take into consideration computational complexity and memory limitations.<br>

So why not try a simpler architecture and train it from scratch. And it worked :)

# Training the model
The model was trained for 24 epochs and these are the loss & accuracy plots:


![Loss plot](Loss.PNG)


![Accuracy plot](Accuracy.PNG)

The best validation accuracy was achieved on the 23rd iteration.

# Results

Now, the best model (the one with the best validation accuracy) detects brain tumor with:<br>

**88.7%** accuracy on the **test set**.<br>
**0.88** f1 score on the **test set**.<br>
These resutls are very good considering that the data is balanced.

**Performance table of the best model:**

| <!-- -->  | Validation set | Test set |
| --------- | -------------- | -------- |
| Accuracy  | 91%            | 89%      |
| F1 score  | 0.91           | 0.88     |


# Project Structure

```
Brain-Tumor-Detection-master/
├── requirements.txt              # Python dependencies
├── predict.py                    # Standalone prediction script
├── streamlit_app.py              # Interactive web application (NEW!)
├── Brain Tumor Detection.ipynb   # Main training notebook
├── Data Augmentation.ipynb       # Data augmentation notebook
├── convert_model.py              # Model format converter
├── augment_data_standalone.py   # Standalone data augmentation
├── models/                       # Pre-trained model files
│   └── cnn-parameters-improvement-*.keras/.model  # Trained models
├── augmented data/               # Augmented dataset (2065 images)
│   ├── yes/                      # Tumor images (1085)
│   └── no/                       # Non-tumor images (980)
├── yes/                          # Original tumor images (155)
├── no/                           # Original non-tumor images (98)
└── logs/                         # TensorBoard logs
```

# Using the Pre-trained Model in Python

You can load and use the pre-trained model in your own Python code:

```python
from tensorflow.keras.models import load_model
import cv2
import numpy as np

# Load the best model
model = load_model('models/cnn-parameters-improvement-23-0.91.model')

# Preprocess your image (see predict.py for full preprocessing function)
image = cv2.imread('path/to/image.jpg')
# ... apply preprocessing (crop, resize to 240x240, normalize) ...
image = np.expand_dims(image, axis=0)

# Make prediction
prediction = model.predict(image)
tumor_detected = prediction[0][0] > 0.5
confidence = prediction[0][0] if tumor_detected else 1 - prediction[0][0]

print(f"Tumor detected: {tumor_detected}")
print(f"Confidence: {confidence*100:.2f}%")
```

Or simply use the provided `predict.py` script which handles all preprocessing automatically.

# TensorBoard Visualization

To view training logs and metrics:

```bash
tensorboard --logdir=logs
```

Then open your browser to `http://localhost:6006`

# Final Notes

What's in the files?

1. **requirements.txt** - All Python dependencies needed to run the project
2. **predict.py** - Standalone script for making predictions on new images
3. **Brain Tumor Detection.ipynb** - Main training and evaluation notebook
4. **Data Augmentation.ipynb** - Data augmentation notebook
5. **models/** - Pre-trained model files. The best model is `cnn-parameters-improvement-23-0.91.model`
6. **augmented data/** - Pre-processed and augmented dataset (ready to use)
7. **yes/** and **no/** - Original dataset folders

# System Requirements

- Python 3.6 or higher
- TensorFlow 2.0 or higher
- At least 4GB RAM (8GB recommended)
- Training on CPU takes 1-2 hours (GPU recommended for faster training)

# Troubleshooting

- **Import errors**: Make sure all dependencies are installed: `pip install -r requirements.txt`
- **Path errors**: The notebooks have been updated for cross-platform compatibility. If you encounter path issues, ensure you're using the latest version.
- **Model not found**: The pre-trained model should be in `models/cnn-parameters-improvement-23-0.91.model`. If missing, you'll need to train the model first using the notebook.

Contributions are welcome!
<br>Thank you!



