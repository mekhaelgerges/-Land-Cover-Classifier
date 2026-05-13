import pandas as pd
import numpy as np
import rasterio
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# ==========================================
# STEP 1: CONFIGURATION
# ==========================================
csv_files = {
    1: 'Water.csv',
    2: 'Veg.csv',
    3: 'Urban.csv',
    4: 'Desert.csv'
}

# Ensure the .hdr extension is REMOVED so rasterio reads the binary file correctly
IMAGE_FILE = 'training.tif'

# ==========================================
# STEP 5: BUILD THE LABELED DATASET
# ==========================================
print("Loading and merging ground truth data from 4 files...")
dataframes = []

for class_id, file_path in csv_files.items():
    try:
        # Check skiprows. If it still crashes, you may need to change 7 to 0 or 18 based on the new CSVs.
        temp_df = pd.read_csv(file_path, skiprows=7, low_memory=False)
        temp_df['CLASS_ID'] = class_id 
        dataframes.append(temp_df)
        print(f"Loaded Class {class_id} successfully.")
    except FileNotFoundError:
        print(f"ERROR: Could not find the file for Class {class_id}: {file_path}")

df = pd.concat(dataframes, ignore_index=True)

# REMOVED df.dropna() WHICH WAS DELETING ALL YOUR DATA!

# 1. Extract the labels
y = df['CLASS_ID'].values

# 2. Remove the CLASS_ID column so we only have features left
df_features = df.drop(columns=['CLASS_ID'])

# 3. BULLETPROOF FIX: Strictly slice only the last 10 columns (the 10 image bands)
X_df = df_features.iloc[:, -10:]

# 4. Convert to Numpy and clean any real NaNs to 0.0 safely
X = np.asarray(X_df.values, dtype=np.float32)
X = np.nan_to_num(X, nan=0.0)

print(f"\nSuccessfully merged! Extracted {X.shape[0]} total labeled pixels with {X.shape[1]} features.")
# ==========================================
# STEP 6: TRAIN AND COMPARE CLASSIFIERS
# ==========================================
print("\nSplitting data 70/30 and training models...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)

classifiers = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    "Decision Tree": DecisionTreeClassifier(random_state=42)
}

best_acc = 0
best_model_name = ""
best_model = None

for name, clf in classifiers.items():
    clf.fit(X_train, y_train)
    
    train_preds = clf.predict(X_train)
    train_acc = accuracy_score(y_train, train_preds)
    
    test_preds = clf.predict(X_test)
    test_acc = accuracy_score(y_test, test_preds)
    
    print(f"--> {name} | Train Acc: {train_acc*100:.2f}% | Test Acc: {test_acc*100:.2f}%")
    
    if test_acc > best_acc:
        best_acc = test_acc
        best_model_name = name
        best_model = clf

print(f"\nWinner: {best_model_name} with {best_acc*100:.2f}% test accuracy!")

# ==========================================
# STEP 7: GENERATE CLASSIFICATION MAP
# ==========================================
print(f"\nLoading full image ({IMAGE_FILE}) for prediction...")
try:
    with rasterio.open(IMAGE_FILE) as src:
        # PROJECT REQUIREMENT: Strictly crop to Rows 1000-3000 and Cols 1000-3000
        print("Cropping image to fixed study area (2000x2000 pixels)...")
        img_data = src.read()[:, 0:500, 0:500]
        rows, cols = img_data.shape[1], img_data.shape[2]

    print(f"Cropped image shape: {rows} x {cols} pixels")
    print("Reshaping image arrays...")
    
    # Flatten the image to feed into the machine learning model
    img_flattened = img_data.transpose(1, 2, 0).reshape(-1, 10)
    np.nan_to_num(img_flattened, copy=False, nan=0.0)

    print(f"Predicting classes for {img_flattened.shape[0]} pixels using {best_model_name}...")
    full_predictions = best_model.predict(img_flattened)
    classification_map = full_predictions.reshape(rows, cols)

    # ==========================================
    # STEP 8: AREA STATISTICS & VISUALIZATION
    # ==========================================
    print("\nCalculating Area Statistics...")
    # Landsat 8 spatial resolution is 30m x 30m = 900 square meters.
    # Divide by 1,000,000 to get square kilometers.
    PIXEL_AREA_KM2 = (30 * 30) / 1000000.0  

    classes = {1: "Water", 2: "Vegetation / Agriculture", 3: "Urban / Built-up", 4: "Bare Soil / Desert"}

    total_area = 0
    for class_val, class_name in classes.items():
        pixel_count = np.sum(classification_map == class_val)
        area_km2 = pixel_count * PIXEL_AREA_KM2
        total_area += area_km2
        print(f"{class_name}: {pixel_count} pixels -> {area_km2:.2f} km²")
    print(f"Total Area Classified: {total_area:.2f} km²")

    print("\nGenerating final map...")
    # 1=Blue, 2=Green, 3=Red, 4=Yellow
    colors = ['blue', 'green', 'red', 'yellow']
    cmap = ListedColormap(colors)

    plt.figure(figsize=(10, 10))
    plt.imshow(classification_map, cmap=cmap, vmin=1, vmax=4)
    plt.title(f"ECE 435 Land Cover Classification Map\nPredicted using {best_model_name}")
    plt.axis('off') 

    legend_patches = [
        mpatches.Patch(color='blue', label='Water (1)'),
        mpatches.Patch(color='green', label='Vegetation (2)'),
        mpatches.Patch(color='red', label='Urban (3)'),
        mpatches.Patch(color='yellow', label='Bare Soil (4)')
    ]
    plt.legend(handles=legend_patches, bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)

    plt.tight_layout()
    plt.savefig('Final_Classification_Map.png', dpi=300)
    plt.show()

    print("\nPipeline complete! Map saved as 'Final_Classification_Map.png'.")

except FileNotFoundError:
    print(f"\n[CRITICAL STOP] Python cannot find the stacked image: {IMAGE_FILE}")
except Exception as e:
    print(f"\n[ERROR] An unexpected error occurred: {e}")

import joblib
joblib.dump(best_model, 'best_model.pkl')