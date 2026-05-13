import streamlit as st
import rasterio
import joblib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches

# Page Config
st.set_page_config(page_title="Satellite Classifier", layout="wide")
st.title("🛰️ Landsat 8 Land Cover Classifier")

# 1. Load the saved model
@st.cache_resource # This keeps the model in memory so it's fast
def load_model():
    return joblib.load('best_model.pkl')

model = load_model()

# 2. Sidebar Configuration
st.sidebar.header("Settings")
crop_size = st.sidebar.slider("Crop Size (Pixels)", 100, 2000, 500)

# 3. File Uploader
uploaded_file = st.file_uploader("Upload your Stacked ENVI Image", type=[ 'tif', 'tiff' ])

if uploaded_file is not None:
    st.info("Processing... Large files may take a moment.")
    
    try:
        with rasterio.open(uploaded_file) as src:
            # We crop a smaller area for the web preview to keep it responsive
            img_data = src.read()[:, 1000:1000+crop_size, 1000:1000+crop_size]
            rows, cols = img_data.shape[1], img_data.shape[2]

            # Flatten and Predict
            img_flattened = img_data.transpose(1, 2, 0).reshape(-1, 10)
            img_flattened = np.nan_to_num(img_flattened)
            
            preds = model.predict(img_flattened)
            classification_map = preds.reshape(rows, cols)

        # 4. Display Result
        col1, col2 = st.columns([3, 1])
        
        with col1:
            fig, ax = plt.subplots(figsize=(10, 10))
            cmap = ListedColormap(['blue', 'green', 'red', 'yellow'])
            ax.imshow(classification_map, cmap=cmap, vmin=1, vmax=4)
            ax.axis('off')
            st.pyplot(fig)

        with col2:
            st.write("### Legend")
            st.markdown("🟦 **Water (1)**")
            st.markdown("🟩 **Vegetation (2)**")
            st.markdown("🟥 **Urban (3)**")
            st.markdown("🟨 **Bare Soil (4)**")
            
            # Show Stats
            pixel_area = (30 * 30) / 1000000.0
            st.write("### Statistics")
            for i, name in {1:"Water", 2:"Veg", 3:"Urban", 4:"Soil"}.items():
                area = np.sum(classification_map == i) * pixel_area
                st.write(f"{name}: {area:.2f} km²")

    except Exception as e:
        st.error(f"Error: {e}")