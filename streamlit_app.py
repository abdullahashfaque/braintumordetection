"""
Brain Tumor Detection - Streamlit Web Application
Interactive frontend for brain tumor detection using MRI images
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os
import tempfile
from predict import predict, crop_brain_contour, IMG_WIDTH, IMG_HEIGHT
# Use the default model path from predict.py, or specify custom path
try:
    from predict import MODEL_PATH
except ImportError:
    MODEL_PATH = 'models/cnn-parameters-improvement-03-0.92.keras'

# Page configuration
st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .tumor-detected {
        background-color: #ffebee;
        border: 2px solid #f44336;
    }
    .no-tumor {
        background-color: #e8f5e9;
        border: 2px solid #4caf50;
    }
    .stProgress > div > div > div > div {
        background-color: #1f77b4;
    }
    </style>
""", unsafe_allow_html=True)

# Title and header
st.markdown('<h1 class="main-header">🧠 Brain Tumor Detection System</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Upload a brain MRI image to detect the presence of tumors using AI</p>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("📋 About")
    st.markdown("""
    This application uses a Convolutional Neural Network (CNN) 
    to detect brain tumors in MRI images.
    
    **Model Performance:**
    - Accuracy: ~92%
    - F1 Score: 0.914
    
    **How to use:**
    1. Upload a brain MRI image (JPG, PNG, JPEG)
    2. Wait for the AI to analyze
    3. View the results and confidence score
    """)
    
    st.header("⚙️ Settings")
    show_cropped = st.checkbox("Show cropped brain region", value=True)
    show_preprocessed = st.checkbox("Show preprocessed image", value=False)
    
    st.header("ℹ️ Information")
    st.markdown("""
    **Note:** This tool is for educational/research purposes only.
    Always consult medical professionals for actual diagnosis.
    """)

# Main content area
col1, col2 = st.columns([1, 1])

with col1:
    st.header("📤 Upload Image")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose a brain MRI image...",
        type=['jpg', 'jpeg', 'png', 'JPG', 'JPEG', 'PNG'],
        help="Upload a brain MRI scan image"
    )
    
    # Example images selector
    st.subheader("Or try example images:")
    example_images = {
        "Tumor Example 1": "yes/Y1.jpg",
        "Tumor Example 2": "yes/Y2.jpg" if os.path.exists("yes/Y2.jpg") else None,
        "No Tumor Example 1": "no/1 no.jpeg" if os.path.exists("no/1 no.jpeg") else None,
        "No Tumor Example 2": "no/2 no.jpeg" if os.path.exists("no/2 no.jpeg") else None,
    }
    
    selected_example = st.selectbox(
        "Select an example:",
        ["None"] + [k for k, v in example_images.items() if v and os.path.exists(v)]
    )
    
    # Determine which image to use
    image_to_process = None
    image_source = None
    
    if uploaded_file is not None:
        image_to_process = uploaded_file
        image_source = "uploaded"
    elif selected_example != "None":
        example_path = example_images[selected_example]
        if example_path and os.path.exists(example_path):
            image_to_process = example_path
            image_source = "example"

with col2:
    st.header("🔍 Analysis Results")
    
    if image_to_process is not None:
        # Create a temporary file if uploaded
        if image_source == "uploaded":
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
                tmp_file.write(uploaded_file.read())
                temp_path = tmp_file.name
        else:
            temp_path = image_to_process
        
        try:
            # Display original image
            if image_source == "uploaded":
                image = Image.open(uploaded_file)
            else:
                image = Image.open(image_to_process)
            
            st.subheader("📷 Original Image")
            st.image(image, use_container_width=True)
            
            # Show progress
            with st.spinner("🔄 Analyzing image... Please wait."):
                # Make prediction
                result = predict(temp_path, model_path=MODEL_PATH, verbose=False)
            
            # Display results
            st.subheader("📊 Prediction Results")
            
            tumor_detected = result['tumor_detected']
            confidence = result['confidence']
            raw_prob = result['raw_probability']
            
            # Result box with conditional styling
            if tumor_detected:
                st.markdown(f"""
                <div class="prediction-box tumor-detected">
                    <h2 style="color: #f44336; margin-bottom: 1rem;">⚠️ TUMOR DETECTED</h2>
                    <p style="font-size: 1.5rem; font-weight: bold;">Confidence: <span style="color: #d32f2f;">{confidence*100:.2f}%</span></p>
                    <p style="color: #666; margin-top: 0.5rem;">The model detected signs of a brain tumor in this MRI scan.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="prediction-box no-tumor">
                    <h2 style="color: #4caf50; margin-bottom: 1rem;">✅ NO TUMOR DETECTED</h2>
                    <p style="font-size: 1.5rem; font-weight: bold;">Confidence: <span style="color: #388e3c;">{confidence*100:.2f}%</span></p>
                    <p style="color: #666; margin-top: 0.5rem;">The model did not detect any signs of a brain tumor in this MRI scan.</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Confidence bar
            st.progress(confidence)
            st.caption(f"Model Confidence: {confidence*100:.2f}%")
            
            # Additional information
            with st.expander("📈 Detailed Statistics"):
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric("Tumor Probability", f"{raw_prob*100:.2f}%")
                with col_b:
                    st.metric("No Tumor Probability", f"{(1-raw_prob)*100:.2f}%")
            
            # Show cropped brain region
            if show_cropped:
                st.subheader("🧠 Cropped Brain Region")
                try:
                    # Load and crop the image
                    img_array = np.array(image)
                    if len(img_array.shape) == 2:  # Grayscale
                        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)
                    elif img_array.shape[2] == 4:  # RGBA
                        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
                    elif img_array.shape[2] == 3:  # RGB
                        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                    
                    cropped = crop_brain_contour(img_array, plot=False)
                    cropped_rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
                    st.image(cropped_rgb, use_container_width=True, caption="Brain region extracted from MRI")
                except Exception as e:
                    st.warning(f"Could not display cropped region: {str(e)}")
            
            # Show preprocessed image
            if show_preprocessed:
                st.subheader("🔧 Preprocessed Image")
                try:
                    from predict import preprocess_image
                    processed = preprocess_image(temp_path)
                    # Remove batch dimension and denormalize for display
                    processed_display = (processed[0] * 255).astype(np.uint8)
                    st.image(processed_display, use_container_width=True, 
                            caption=f"Preprocessed image ({IMG_WIDTH}x{IMG_HEIGHT})")
                except Exception as e:
                    st.warning(f"Could not display preprocessed image: {str(e)}")
            
            # Clean up temporary file
            if image_source == "uploaded" and os.path.exists(temp_path):
                os.unlink(temp_path)
                
        except Exception as e:
            st.error(f"❌ Error processing image: {str(e)}")
            st.info("Please make sure you've uploaded a valid brain MRI image.")
            if image_source == "uploaded" and 'temp_path' in locals() and os.path.exists(temp_path):
                os.unlink(temp_path)
    
    else:
        st.info("👆 Please upload an image or select an example image to get started.")
        
        # Show instructions
        st.markdown("""
        ### 📝 Instructions:
        1. **Upload an image** using the file uploader on the left
        2. Or **select an example** from the dropdown
        3. Wait for the AI to analyze the image
        4. View the results and confidence score
        
        ### 📋 Supported Formats:
        - JPEG (.jpg, .jpeg)
        - PNG (.png)
        
        ### ⚠️ Important Notes:
        - This tool is for educational/research purposes
        - Always consult medical professionals for diagnosis
        - Results are based on AI predictions, not medical advice
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem;">
    <p>Brain Tumor Detection System | Powered by Deep Learning & Streamlit</p>
    <p style="font-size: 0.8rem;">For educational purposes only. Not a substitute for professional medical diagnosis.</p>
</div>
""", unsafe_allow_html=True)

