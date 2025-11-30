"""
Brain Tumor Detection - Prediction Script
This script allows you to use the pre-trained model to predict brain tumors in MRI images.
"""

import os
import sys
import cv2
import imutils
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

# Constants
IMG_WIDTH, IMG_HEIGHT = 240, 240
# Default model path - will try both .keras and .model formats
MODEL_PATH = 'models/cnn-parameters-improvement-03-0.92.keras'


def crop_brain_contour(image, plot=False):
    """
    Crop the brain region from the MRI image.
    
    Arguments:
        image: Input MRI image
        plot: Whether to plot the original and cropped images
    
    Returns:
        Cropped image containing only the brain region
    """
    # Convert the image to grayscale, and blur it slightly
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Threshold the image, then perform a series of erosions +
    # dilations to remove any small regions of noise
    thresh = cv2.threshold(gray, 45, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=2)

    # Find contours in thresholded image, then grab the largest one
    cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    
    if len(cnts) == 0:
        print("Warning: No contours found. Using original image.")
        return image
    
    c = max(cnts, key=cv2.contourArea)

    # Find the extreme points
    extLeft = tuple(c[c[:, :, 0].argmin()][0])
    extRight = tuple(c[c[:, :, 0].argmax()][0])
    extTop = tuple(c[c[:, :, 1].argmin()][0])
    extBot = tuple(c[c[:, :, 1].argmax()][0])
    
    # Crop new image out of the original image using the four extreme points
    new_image = image[extTop[1]:extBot[1], extLeft[0]:extRight[0]]
    
    if plot:
        import matplotlib.pyplot as plt
        plt.figure()
        plt.subplot(1, 2, 1)
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.title('Original Image')
        plt.axis('off')
        plt.subplot(1, 2, 2)
        plt.imshow(cv2.cvtColor(new_image, cv2.COLOR_BGR2RGB))
        plt.title('Cropped Image')
        plt.axis('off')
        plt.show()
    
    return new_image


def preprocess_image(image_path):
    """
    Preprocess an image for prediction.
    
    Arguments:
        image_path: Path to the image file
    
    Returns:
        Preprocessed image array ready for model input
    """
    # Load the image
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    
    # Crop the brain region
    image = crop_brain_contour(image, plot=False)
    
    # Resize the image
    image = cv2.resize(image, dsize=(IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_CUBIC)
    
    # Normalize pixel values to [0, 1]
    image = image / 255.0
    
    # Add batch dimension
    image = np.expand_dims(image, axis=0)
    
    return image


def predict(image_path, model_path=MODEL_PATH, verbose=True):
    """
    Predict whether a brain tumor is present in the given image.
    
    Arguments:
        image_path: Path to the MRI image
        model_path: Path to the trained model file
        verbose: Whether to print prediction details
    
    Returns:
        Dictionary containing prediction results
    """
    # Load the model - handle both .keras (new) and .model (old SavedModel) formats
    actual_model_path = model_path
    use_tf_load = False
    
    if not os.path.exists(model_path):
        # Try alternative extension if default not found
        if model_path.endswith('.keras'):
            alt_path = model_path.replace('.keras', '.model')
        elif model_path.endswith('.model'):
            alt_path = model_path.replace('.model', '.keras')
        else:
            alt_path = None
        
        if alt_path and os.path.exists(alt_path):
            actual_model_path = alt_path
            # If we found a .model file, we need to use tf.keras.models.load_model
            if alt_path.endswith('.model'):
                use_tf_load = True
        else:
            raise FileNotFoundError(f"Model not found: {model_path} (also checked: {alt_path if alt_path else 'N/A'})")
    elif model_path.endswith('.model'):
        # If the provided path is .model, use TensorFlow's load_model
        use_tf_load = True
    
    if verbose:
        print(f"Loading model from {actual_model_path}...")
    
    # Use appropriate loading method based on format
    if use_tf_load:
        # Old SavedModel format - use TensorFlow's load_model
        try:
            model = tf.keras.models.load_model(actual_model_path)
        except Exception as e:
            raise ValueError(f"Could not load SavedModel format. Keras 3.x has limited SavedModel support. Error: {e}")
    else:
        # New .keras format
        model = load_model(actual_model_path)
    
    # Preprocess the image
    if verbose:
        print(f"Preprocessing image: {image_path}...")
    processed_image = preprocess_image(image_path)
    
    # Make prediction
    if verbose:
        print("Making prediction...")
    prediction_prob = model.predict(processed_image, verbose=0)[0][0]
    prediction_class = 1 if prediction_prob > 0.5 else 0
    
    result = {
        'image_path': image_path,
        'tumor_detected': bool(prediction_class),
        'confidence': float(prediction_prob) if prediction_class else float(1 - prediction_prob),
        'raw_probability': float(prediction_prob)
    }
    
    if verbose:
        print("\n" + "="*50)
        print("PREDICTION RESULTS")
        print("="*50)
        print(f"Image: {image_path}")
        print(f"Tumor Detected: {'YES' if result['tumor_detected'] else 'NO'}")
        print(f"Confidence: {result['confidence']*100:.2f}%")
        print(f"Raw Probability: {result['raw_probability']*100:.2f}%")
        print("="*50 + "\n")
    
    return result


def predict_batch(image_dir, model_path=MODEL_PATH):
    """
    Predict on all images in a directory.
    
    Arguments:
        image_dir: Directory containing images
        model_path: Path to the trained model file
    
    Returns:
        List of prediction results
    """
    # Load the model once
    print(f"Loading model from {model_path}...")
    model = load_model(model_path)
    
    # Get all image files
    image_extensions = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
    image_files = [f for f in os.listdir(image_dir) 
                   if f.lower().endswith(image_extensions)]
    
    if len(image_files) == 0:
        print(f"No image files found in {image_dir}")
        return []
    
    results = []
    for i, filename in enumerate(image_files, 1):
        image_path = os.path.join(image_dir, filename)
        print(f"\n[{i}/{len(image_files)}] Processing: {filename}")
        try:
            result = predict(image_path, model_path=model_path, verbose=False)
            results.append(result)
            print(f"  Result: {'TUMOR DETECTED' if result['tumor_detected'] else 'NO TUMOR'} "
                  f"(Confidence: {result['confidence']*100:.2f}%)")
        except Exception as e:
            print(f"  Error processing {filename}: {str(e)}")
            results.append({
                'image_path': image_path,
                'error': str(e)
            })
    
    return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  Single image:  python predict.py <image_path>")
        print("  Batch mode:    python predict.py <image_directory> --batch")
        print("\nExample:")
        print("  python predict.py yes/Y1.jpg")
        print("  python predict.py test_images/ --batch")
        sys.exit(1)
    
    path = sys.argv[1]
    
    if '--batch' in sys.argv or os.path.isdir(path):
        # Batch mode
        predict_batch(path)
    else:
        # Single image mode
        try:
            predict(path)
        except Exception as e:
            print(f"Error: {str(e)}")
            sys.exit(1)

