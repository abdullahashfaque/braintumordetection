"""
Standalone Data Augmentation Script
This script performs data augmentation without requiring TensorFlow/Keras.
Uses OpenCV and other standard libraries.
"""

import cv2
import numpy as np
import os
from os import listdir
import time
import random

def hms_string(sec_elapsed):
    """Nicely formatted time string"""
    h = int(sec_elapsed / (60 * 60))
    m = int((sec_elapsed % (60 * 60)) / 60)
    s = sec_elapsed % 60
    return f"{h}:{m}:{round(s,1)}"

def augment_image(image, augmentation_type):
    """
    Apply a single augmentation to an image.
    
    Arguments:
        image: Input image (numpy array)
        augmentation_type: Type of augmentation to apply
    
    Returns:
        Augmented image
    """
    if augmentation_type == 'rotate':
        angle = random.uniform(-10, 10)
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    
    elif augmentation_type == 'flip_horizontal':
        return cv2.flip(image, 1)
    
    elif augmentation_type == 'flip_vertical':
        return cv2.flip(image, 0)
    
    elif augmentation_type == 'brightness':
        factor = random.uniform(0.3, 1.0)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hsv[:, :, 2] = cv2.multiply(hsv[:, :, 2], factor)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    elif augmentation_type == 'shift':
        tx = random.uniform(-0.1, 0.1) * image.shape[1]
        ty = random.uniform(-0.1, 0.1) * image.shape[0]
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        return cv2.warpAffine(image, M, (image.shape[1], image.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    
    elif augmentation_type == 'shear':
        shear_factor = random.uniform(-0.1, 0.1)
        h, w = image.shape[:2]
        M = np.float32([[1, shear_factor, 0], [0, 1, 0]])
        return cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    
    else:
        return image

def augment_data(file_dir, n_generated_samples, save_to_dir):
    """
    Augment images in a directory.
    
    Arguments:
        file_dir: Directory containing source images
        n_generated_samples: Number of augmented images to generate per source image
        save_to_dir: Directory to save augmented images
    """
    augmentation_types = ['rotate', 'flip_horizontal', 'flip_vertical', 'brightness', 'shift', 'shear']
    
    for filename in listdir(file_dir):
        if not filename.lower().endswith(('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')):
            continue
            
        # Load the image
        image_path = os.path.join(file_dir, filename)
        image = cv2.imread(image_path)
        
        if image is None:
            print(f"Warning: Could not read {image_path}")
            continue
        
        # Generate augmented images
        for i in range(n_generated_samples):
            # Randomly select augmentation types (can combine multiple)
            aug_image = image.copy()
            
            # Apply 1-3 random augmentations
            num_augs = random.randint(1, 3)
            selected_augs = random.sample(augmentation_types, num_augs)
            
            for aug_type in selected_augs:
                aug_image = augment_image(aug_image, aug_type)
            
            # Save augmented image
            base_name = os.path.splitext(filename)[0]
            save_path = os.path.join(save_to_dir, f'aug_{base_name}_{i+1}.jpg')
            cv2.imwrite(save_path, aug_image)
        
        print(f"Generated {n_generated_samples} augmented images from {filename}")

def data_summary(main_path):
    """Print summary of data in the directory"""
    yes_path = os.path.join(main_path, 'yes')
    no_path = os.path.join(main_path, 'no')
    
    m_pos = len([f for f in listdir(yes_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    m_neg = len([f for f in listdir(no_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    m = m_pos + m_neg
    
    pos_prec = (m_pos * 100.0) / m if m > 0 else 0
    neg_prec = (m_neg * 100.0) / m if m > 0 else 0
    
    print(f"Number of examples: {m}")
    print(f"Percentage of positive examples: {pos_prec}%, number of pos examples: {m_pos}")
    print(f"Percentage of negative examples: {neg_prec}%, number of neg examples: {m_neg}")

if __name__ == "__main__":
    start_time = time.time()
    
    # Define paths
    yes_path = 'yes'
    no_path = 'no'
    augmented_data_path = 'augmented data'
    
    # Create directories if they don't exist
    os.makedirs(os.path.join(augmented_data_path, 'yes'), exist_ok=True)
    os.makedirs(os.path.join(augmented_data_path, 'no'), exist_ok=True)
    
    print("Starting data augmentation...")
    print("Augmenting 'yes' (tumor) images...")
    augment_data(file_dir=yes_path, n_generated_samples=6, save_to_dir=os.path.join(augmented_data_path, 'yes'))
    
    print("\nAugmenting 'no' (no tumor) images...")
    augment_data(file_dir=no_path, n_generated_samples=9, save_to_dir=os.path.join(augmented_data_path, 'no'))
    
    end_time = time.time()
    execution_time = (end_time - start_time)
    print(f"\nElapsed time: {hms_string(execution_time)}")
    
    print("\nData summary after augmentation:")
    data_summary(augmented_data_path)


