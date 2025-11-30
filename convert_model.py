"""
Convert old SavedModel (.model) format to new Keras 3 (.keras) format
This script helps migrate old models to be compatible with Keras 3.x
"""

import os
import sys
import tensorflow as tf

def convert_savedmodel_to_keras(savedmodel_path, output_path):
    """
    Convert a SavedModel to Keras 3 .keras format
    
    Arguments:
        savedmodel_path: Path to the SavedModel directory
        output_path: Path where the .keras file should be saved
    """
    if not os.path.exists(savedmodel_path):
        raise FileNotFoundError(f"SavedModel not found: {savedmodel_path}")
    
    print(f"Loading SavedModel from {savedmodel_path}...")
    
    # Load the SavedModel using TensorFlow
    try:
        model = tf.keras.models.load_model(savedmodel_path)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading SavedModel: {e}")
        print("\nTrying alternative loading method...")
        # Alternative: use tf.saved_model.load and reconstruct
        try:
            loaded = tf.saved_model.load(savedmodel_path)
            # This is more complex and may not work for all models
            raise NotImplementedError(
                "Direct SavedModel conversion requires model reconstruction. "
                "Please retrain the model with Keras 3.x to get .keras format."
            )
        except Exception as e2:
            raise ValueError(f"Could not load SavedModel: {e2}")
    
    # Save in new .keras format
    print(f"Saving model in .keras format to {output_path}...")
    model.save(output_path, save_format='keras')
    print(f"Successfully converted and saved to {output_path}!")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python convert_model.py <input_model_path> [output_path]")
        print("\nExample:")
        print("  python convert_model.py models/cnn-parameters-improvement-23-0.91.model")
        print("  python convert_model.py models/cnn-parameters-improvement-23-0.91.model models/cnn-parameters-improvement-23-0.91.keras")
        sys.exit(1)
    
    input_path = sys.argv[1]
    
    if len(sys.argv) >= 3:
        output_path = sys.argv[2]
    else:
        # Auto-generate output path
        if input_path.endswith('.model'):
            output_path = input_path.replace('.model', '.keras')
        else:
            output_path = input_path + '.keras'
    
    try:
        convert_savedmodel_to_keras(input_path, output_path)
        print("\nConversion complete! You can now use the .keras file with Keras 3.x")
    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(1)

