# Medicine / Pill Identification and Verification System
# Group 10 — General Sir John Kotelawala Defence University

## Project Files

| File | Where to run | Purpose |
|------|-------------|---------|
| STEP1_organize_drive.ipynb_content.py | Google Colab | Organize 5,000 images in Drive |
| STEP2_preprocessing.ipynb_content.py | Google Colab | Preprocess all images |
| STEP3_feature_extraction.ipynb_content.py | Google Colab | Extract shape/color features |
| STEP4_train_model.ipynb_content.py | Google Colab | Train CNN + RF classifiers |
| pill_identifier.py | VS Code (your PC) | Final inference app |
| requirements.txt | VS Code terminal | Install dependencies |

---

## HOW TO USE EACH FILE IN GOOGLE COLAB

### Important: Each .py file = one Colab notebook

1. Go to https://colab.research.google.com
2. Create a new notebook
3. Copy each CELL block into separate code cells
4. Run cells one by one (Shift+Enter)

---

## STEP-BY-STEP GUIDE

### STEP 1 — Organize your Drive images (Colab)

1. Open Google Colab
2. Create new notebook
3. Copy ALL code from STEP1_organize_drive.ipynb_content.py
4. EDIT this line to match your Drive folder:
   SOURCE_FOLDER = '/content/drive/MyDrive/YOUR_FOLDER_NAME'
5. Run all cells
6. Check that pills_organized/ folder was created in Drive

### STEP 2 — Preprocess images (Colab)

1. Create new Colab notebook
2. Copy code from STEP2_preprocessing.ipynb_content.py
3. Edit ORGANIZED_FOLDER path if needed
4. Run all cells — this saves preprocessed images to Drive

### STEP 3 — Extract features (Colab)

1. Create new Colab notebook
2. Copy code from STEP3_feature_extraction.ipynb_content.py
3. Run all cells
4. This saves: pills_features_X.npy, pills_labels_shape.npy, pills_labels_color.npy

### STEP 4 — Train model (Colab)

1. Create new Colab notebook
2. Copy code from STEP4_train_model.ipynb_content.py
3. Make sure to use GPU: Runtime > Change runtime type > GPU
4. Run all cells
5. After training, download these 4 files from Drive to your PC:
   - pill_cnn_model.h5
   - pill_cnn_best.h5
   - pill_sklearn_models.pkl
   - pill_class_indices.json

### STEP 5 — Run in VS Code

1. Create a project folder on your PC, e.g. C:/pill_project/
2. Put pill_identifier.py in that folder
3. Create a subfolder: C:/pill_project/models/
4. Put the 4 downloaded model files inside models/
5. Open VS Code terminal in that folder
6. Run: pip install -r requirements.txt
7. Run the app:
   python pill_identifier.py --image path/to/pill.jpg
   OR interactive mode:
   python pill_identifier.py

---

## OUTPUT

When you run the app, you get:
- Shape name (round, oval, capsule, etc.)
- Color (white, blue, red, etc.)
- Multi-color detection
- CNN confidence score
- A visualization window with:
  - Original image
  - Contour overlay
  - Binary mask
  - Canny edges
  - Sobel edges
  - Full result summary

---

## TROUBLESHOOTING

Problem: "No images found"
Fix: Double-check your SOURCE_FOLDER path in Step 1

Problem: "CNN model failed to load"
Fix: Make sure pill_cnn_model.h5 is inside the models/ folder

Problem: Low accuracy
Fix: Make sure images are organized into shape-named folders before training

Problem: TensorFlow not installed
Fix: pip install tensorflow (may take a few minutes)

---

## TECHNOLOGIES USED

- Python 3.x
- OpenCV — image processing, contour detection, edge detection
- NumPy — numerical operations
- TensorFlow/Keras — CNN model training
- scikit-learn — Random Forest classifier
- Matplotlib — visualization
