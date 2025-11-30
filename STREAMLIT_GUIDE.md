# Streamlit Web Application Guide

## 🚀 Quick Start

### 1. Install Dependencies

Make sure you have all required packages installed:

```bash
pip install -r requirements.txt
```

Or install Streamlit separately:

```bash
pip install streamlit Pillow
```

### 2. Run the Streamlit App

```bash
streamlit run streamlit_app.py
```

The app will automatically open in your default web browser at `http://localhost:8501`

### 3. Using the Application

1. **Upload an Image:**
   - Click "Browse files" or drag and drop a brain MRI image
   - Supported formats: JPG, JPEG, PNG

2. **Or Use Example Images:**
   - Select an example from the dropdown menu
   - Examples are loaded from the `yes/` and `no/` folders

3. **View Results:**
   - The AI will analyze the image automatically
   - Results show:
     - Tumor detection status (YES/NO)
     - Confidence percentage
     - Cropped brain region (optional)
     - Preprocessed image (optional)

## 📋 Features

- ✅ **Interactive UI** - Easy-to-use web interface
- ✅ **Image Upload** - Drag & drop or file browser
- ✅ **Example Images** - Try pre-loaded examples
- ✅ **Real-time Analysis** - Instant predictions
- ✅ **Visual Results** - See original, cropped, and preprocessed images
- ✅ **Confidence Scores** - Detailed probability metrics
- ✅ **Responsive Design** - Works on desktop and mobile

## 🎨 Customization

### Change Model Path

Edit `streamlit_app.py` and update the `MODEL_PATH` import:

```python
from predict import predict, crop_brain_contour, IMG_WIDTH, IMG_HEIGHT
# Or specify custom model path
MODEL_PATH = 'models/your-model.keras'
```

### Modify UI

The app uses custom CSS for styling. Edit the `st.markdown()` section with CSS to change colors, fonts, etc.

### Add More Features

You can extend the app by:
- Adding batch upload functionality
- Showing model architecture
- Adding image history
- Exporting results as PDF

## 🌐 Deploying Online

### Streamlit Cloud (Free)

1. Push your code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repository
4. Deploy!

### Other Platforms

- **Heroku** - Use Procfile: `web: streamlit run streamlit_app.py --server.port=$PORT --server.address=0.0.0.0`
- **AWS EC2** - Run streamlit with public IP
- **Docker** - Containerize the application

## 🐛 Troubleshooting

**Problem:** `ModuleNotFoundError: No module named 'streamlit'`  
**Solution:** `pip install streamlit`

**Problem:** Model not found  
**Solution:** Make sure the model file exists in the `models/` directory

**Problem:** Image upload fails  
**Solution:** Check file format (JPG, PNG) and file size (should be reasonable)

**Problem:** App runs but predictions fail  
**Solution:** Ensure TensorFlow and all dependencies are properly installed

## 📝 Notes

- The app loads the model on first prediction (may take a few seconds)
- Large images are automatically resized
- Temporary files are cleaned up after processing
- Results are for educational purposes only

## 🔗 Related Files

- `predict.py` - Core prediction functions
- `streamlit_app.py` - Streamlit web application
- `requirements.txt` - Python dependencies

