
import cv2
import numpy as np
import os
import sys
import json
import pickle
import argparse
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

# ---- Suppress TF logs ----
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# =====================================================
# CONFIGURATION
# =====================================================
MODELS_DIR  = os.path.join(os.path.dirname(__file__), 'models')
CNN_MODEL   = os.path.join(MODELS_DIR, 'pill_cnn_model.h5')
SKL_MODEL   = os.path.join(MODELS_DIR, 'pill_sklearn_models.pkl')
CLASS_IDX   = os.path.join(MODELS_DIR, 'pill_class_indices.json')
IMG_SIZE    = (128, 128)

# Color definitions (HSV ranges)
SINGLE_COLORS = {
    'white':     ([0,   0,   200], [180, 30,  255]),
    'off_white': ([0,   0,   170], [180, 40,  210]),
    'yellow':    ([20,  100, 100], [35,  255, 255]),
    'orange':    ([5,   100, 100], [20,  255, 255]),
    'red':       ([0,   100, 100], [10,  255, 255]),
    'pink':      ([145, 50,  150], [180, 200, 255]),
    'purple':    ([120, 50,  50],  [150, 255, 255]),
    'blue':      ([90,  50,  50],  [130, 255, 255]),
    'green':     ([36,  50,  50],  [89,  255, 255]),
    'brown':     ([10,  100, 50],  [20,  200, 150]),
    'gray':      ([0,   0,   80],  [180, 30,  170]),
    'black':     ([0,   0,   0],   [180, 255, 80]),
    'beige':     ([15,  20,  180], [30,  80,  240]),
    'tan':       ([15,  40,  140], [25,  100, 200]),
    'gold':      ([22,  100, 150], [32,  255, 255]),
}

# =====================================================
# PREPROCESSING
# =====================================================
def preprocess_image(img_bgr, target_size=IMG_SIZE):
    """Preprocess a single pill image."""
    img_resized = cv2.resize(img_bgr, target_size, interpolation=cv2.INTER_AREA)
    gray        = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    blurred     = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary   = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel      = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    binary      = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    binary      = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  kernel, iterations=1)
    return img_resized, gray, blurred, binary


# =====================================================
# FEATURE EXTRACTION
# =====================================================
def extract_shape_features(img_bgr, binary_mask):
    """Extract shape descriptors."""
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, None

    contour   = max(contours, key=cv2.contourArea)
    area      = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if area < 50:
        return None, None, None

    x, y, w, h  = cv2.boundingRect(contour)
    aspect_ratio = float(w) / (h + 1e-6)
    extent       = area / ((w * h) + 1e-6)
    circularity  = (4 * np.pi * area) / ((perimeter ** 2) + 1e-6)
    hull         = cv2.convexHull(contour)
    hull_area    = cv2.contourArea(hull)
    convexity    = area / (hull_area + 1e-6)
    epsilon      = 0.02 * perimeter
    approx       = cv2.approxPolyDP(contour, epsilon, True)
    num_vertices = len(approx)
    moments      = cv2.moments(contour)
    hu           = cv2.HuMoments(moments).flatten()
    hu_log       = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)

    if len(contour) >= 5:
        ellipse       = cv2.fitEllipse(contour)
        ellipse_ratio = ellipse[1][0] / (ellipse[1][1] + 1e-6)
    else:
        ellipse_ratio = aspect_ratio

    shape_name = classify_shape_rules(circularity, aspect_ratio, num_vertices, extent, convexity)

    feature_vec = np.array([
        aspect_ratio, extent, circularity, convexity,
        float(num_vertices), ellipse_ratio,
        area / (img_bgr.shape[0] * img_bgr.shape[1]),
        perimeter / (2 * (img_bgr.shape[0] + img_bgr.shape[1])),
        *hu_log[:7]
    ])

    shape_info = {
        'name':          shape_name,
        'aspect_ratio':  round(aspect_ratio, 3),
        'circularity':   round(circularity, 3),
        'num_vertices':  num_vertices,
        'area':          int(area),
        'perimeter':     round(perimeter, 1),
        'convexity':     round(convexity, 3),
    }
    return shape_info, contour, feature_vec


def classify_shape_rules(circularity, aspect_ratio, num_vertices, extent, convexity):
    if circularity > 0.85 and 0.8 < aspect_ratio < 1.2:
        return 'round'
    if circularity > 0.65 and 1.2 <= aspect_ratio <= 1.8:
        return 'oval'
    if aspect_ratio > 1.8:
        return 'oblong' if circularity > 0.6 else 'capsule'
    if num_vertices == 3:
        return 'triangle'
    if num_vertices == 4:
        return 'square' if 0.9 < aspect_ratio < 1.1 else 'rectangle'
    if num_vertices == 5:
        return 'pentagon'
    if num_vertices == 6:
        return 'hexagon'
    if num_vertices == 8:
        return 'octagon'
    if convexity < 0.85 and circularity < 0.7:
        return 'heart'
    return 'unknown'


def extract_color_features(img_bgr, mask=None):
    """Detect dominant color and multi-color pills."""
    img_hsv  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h_hist   = cv2.calcHist([img_hsv], [0], mask, [18], [0, 180]).flatten()
    s_hist   = cv2.calcHist([img_hsv], [1], mask, [8],  [0, 256]).flatten()
    v_hist   = cv2.calcHist([img_hsv], [2], mask, [8],  [0, 256]).flatten()
    h_hist  /= (h_hist.sum() + 1e-6)
    s_hist  /= (s_hist.sum() + 1e-6)
    v_hist  /= (v_hist.sum() + 1e-6)
    color_hist = np.concatenate([h_hist, s_hist, v_hist])

    total_pix  = np.sum(mask > 0) if mask is not None else img_bgr.shape[0] * img_bgr.shape[1]
    scores     = {}
    for cname, (lo, hi) in SINGLE_COLORS.items():
        cmask = cv2.inRange(img_hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        if mask is not None:
            cmask = cv2.bitwise_and(cmask, cmask, mask=mask)
        scores[cname] = int(np.sum(cmask > 0))

    sorted_c = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    dominant = sorted_c[0][0] if sorted_c[0][1] > 0 else 'unknown'
    multi    = [c for c, s in sorted_c[:3] if s / (total_pix + 1e-6) > 0.15]
    is_multi = len(multi) >= 2

    return {
        'dominant_color': dominant,
        'multi_colors':   multi if is_multi else [dominant],
        'is_multicolor':  is_multi,
        'color_hist':     color_hist,
        'color_scores':   dict(sorted_c[:5]),
    }


def detect_boundary(img_bgr):
    """Canny + Sobel edge detection."""
    gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    canny   = cv2.Canny(blurred, 50, 150)
    sobelx  = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    sobely  = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    sobel   = np.sqrt(sobelx**2 + sobely**2)
    sobel   = (sobel / (sobel.max() + 1e-6) * 255).astype(np.uint8)
    return canny, sobel


# =====================================================
# MODEL LOADING
# =====================================================
def load_models():
    """Load CNN + sklearn models from disk."""
    models = {}

    # CNN model
    if os.path.exists(CNN_MODEL):
        try:
            import tensorflow as tf
            models['cnn'] = tf.keras.models.load_model(CNN_MODEL)
            print("[OK] CNN model loaded")
        except Exception as e:
            print(f"[WARN] CNN model failed: {e}")

    # Class index mapping
    if os.path.exists(CLASS_IDX):
        with open(CLASS_IDX) as f:
            idx_data = json.load(f)
        models['idx_to_class'] = idx_data.get('idx_to_class', {})
        print("[OK] Class indices loaded")

    # Sklearn models
    if os.path.exists(SKL_MODEL):
        try:
            with open(SKL_MODEL, 'rb') as f:
                skl = pickle.load(f)
            models.update(skl)
            print("[OK] Sklearn models loaded")
        except Exception as e:
            print(f"[WARN] Sklearn models failed: {e}")

    if not models:
        print("[INFO] No trained models found — using rule-based classification only.")
    return models


# =====================================================
# PREDICTION
# =====================================================
def predict_pill(img_path, models):
    """
    Full prediction pipeline for a pill image.
    Returns: result dict with shape, color, boundary info
    """
    # Load image
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise ValueError(f"Cannot read image: {img_path}")

    original_bgr = img_bgr.copy()
    img_bgr, gray, blurred, binary = preprocess_image(img_bgr)

    # Feature extraction
    shape_info, contour, shape_vec = extract_shape_features(img_bgr, binary)
    color_info                     = extract_color_features(img_bgr, binary)
    canny_edges, sobel_edges       = detect_boundary(img_bgr)

    if shape_info is None:
        shape_info = {'name': 'unknown', 'circularity': 0, 'aspect_ratio': 0, 'num_vertices': 0}

    result = {
        'image_path':    img_path,
        'shape':         shape_info,
        'color':         color_info,
        'binary_mask':   binary,
        'canny_edges':   canny_edges,
        'sobel_edges':   sobel_edges,
        'contour':       contour,
        'img_bgr':       img_bgr,
        'original_bgr':  original_bgr,
    }

    # CNN prediction (if model available)
    if 'cnn' in models:
        img_norm = cv2.resize(original_bgr, IMG_SIZE).astype(np.float32) / 255.0
        img_inp  = np.expand_dims(img_norm, axis=0)
        # BGR → RGB for CNN
        img_inp[:, :, :, [0, 2]] = img_inp[:, :, :, [2, 0]]
        probs = models['cnn'].predict(img_inp, verbose=0)[0]
        top_idx   = int(np.argmax(probs))
        top_conf  = float(probs[top_idx])
        idx_map   = models.get('idx_to_class', {})
        cnn_label = idx_map.get(str(top_idx), f'class_{top_idx}')

        result['cnn_prediction']  = cnn_label
        result['cnn_confidence']  = round(top_conf * 100, 1)
        result['cnn_top3']        = [
            (idx_map.get(str(i), f'class_{i}'), round(float(probs[i]) * 100, 1))
            for i in np.argsort(probs)[::-1][:3]
        ]

    # Sklearn shape prediction
    if 'shape_model' in models and shape_vec is not None:
        combined = np.concatenate([shape_vec, color_info['color_hist']])
        skl_shape = models['shape_model'].predict(combined.reshape(1, -1))[0]
        skl_label = models['le_shape'].inverse_transform([skl_shape])[0]
        result['skl_shape'] = skl_label

    return result


# =====================================================
# VISUALIZATION
# =====================================================
def visualize_result(result):
    """Display comprehensive output — 2×3 grid."""
    img_rgb = cv2.cvtColor(result['img_bgr'], cv2.COLOR_BGR2RGB)
    shape   = result['shape']
    color   = result['color']

    # Draw contour on image
    img_contour = img_rgb.copy()
    if result['contour'] is not None:
        cv2.drawContours(img_contour, [result['contour']], -1, (255, 50, 50), 2)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Pill Identification & Verification System', fontsize=14, fontweight='bold')

    # 1. Original
    axes[0,0].imshow(img_rgb)
    axes[0,0].set_title('Input Image')

    # 2. Contour overlay
    axes[0,1].imshow(img_contour)
    axes[0,1].set_title(f"Shape: {shape['name'].upper()}")

    # 3. Binary mask
    axes[0,2].imshow(result['binary_mask'], cmap='gray')
    axes[0,2].set_title('Binary Mask (Segmentation)')

    # 4. Canny edges
    axes[1,0].imshow(result['canny_edges'], cmap='gray')
    axes[1,0].set_title('Canny Edge Detection')

    # 5. Sobel edges
    axes[1,1].imshow(result['sobel_edges'], cmap='hot')
    axes[1,1].set_title('Sobel Edge Magnitude')

    # 6. Results summary
    axes[1,2].axis('off')
    summary_lines = [
        f"FILE: {os.path.basename(result['image_path'])}",
        "",
        f"SHAPE ANALYSIS",
        f"  Detected:    {shape['name'].upper()}",
        f"  Circularity: {shape.get('circularity', 0):.3f}",
        f"  Aspect Ratio:{shape.get('aspect_ratio', 0):.3f}",
        f"  Vertices:    {shape.get('num_vertices', 0)}",
        "",
        f"COLOR ANALYSIS",
        f"  Dominant:    {color['dominant_color'].upper()}",
        f"  Multi-color: {'YES' if color['is_multicolor'] else 'NO'}",
        f"  Colors:      {', '.join(color['multi_colors'])}",
    ]

    if 'cnn_prediction' in result:
        summary_lines += [
            "",
            f"CNN PREDICTION",
            f"  Class:       {result['cnn_prediction'].upper()}",
            f"  Confidence:  {result['cnn_confidence']}%",
        ]
        for label, conf in result.get('cnn_top3', []):
            summary_lines.append(f"    {label}: {conf}%")

    if 'skl_shape' in result:
        summary_lines += [
            "",
            f"ML SHAPE:  {result['skl_shape'].upper()}",
        ]

    y_pos = 0.97
    for line in summary_lines:
        is_header = line.startswith('FILE') or line.endswith('ANALYSIS') or line.endswith('PREDICTION')
        weight    = 'bold' if is_header else 'normal'
        size      = 10 if is_header else 9
        axes[1,2].text(0.02, y_pos, line, transform=axes[1,2].transAxes,
                       fontsize=size, fontweight=weight, verticalalignment='top',
                       fontfamily='monospace')
        y_pos -= 0.065

    for ax in axes.flat:
        ax.axis('off')

    plt.tight_layout()
    plt.savefig('pill_result.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\nResult saved as: pill_result.png")


def print_result(result):
    """Print result to terminal."""
    shape = result['shape']
    color = result['color']
    print("\n" + "="*55)
    print("  PILL IDENTIFICATION RESULT")
    print("="*55)
    print(f"  Image: {os.path.basename(result['image_path'])}")
    print("-"*55)
    print(f"  SHAPE:       {shape['name'].upper()}")
    print(f"  Circularity: {shape.get('circularity', 0):.3f}  "
          f"(1.0 = perfect circle)")
    print(f"  Aspect Ratio:{shape.get('aspect_ratio', 0):.3f}")
    print(f"  Vertices:    {shape.get('num_vertices', 0)}")
    print("-"*55)
    print(f"  COLOR:       {color['dominant_color'].upper()}")
    if color['is_multicolor']:
        print(f"  MULTI-COLOR: {' / '.join([c.upper() for c in color['multi_colors']])}")
    print("-"*55)
    if 'cnn_prediction' in result:
        print(f"  CNN CLASS:   {result['cnn_prediction'].upper()}")
        print(f"  CONFIDENCE:  {result['cnn_confidence']}%")
        print(f"  TOP 3:")
        for lbl, conf in result.get('cnn_top3', []):
            print(f"    {lbl:20s} {conf}%")
    print("="*55)


# =====================================================
# MAIN
# =====================================================
def main():
    parser = argparse.ArgumentParser(description='Pill Identifier')
    parser.add_argument('--image', type=str, help='Path to pill image')
    parser.add_argument('--no-gui', action='store_true', help='Print results only, no plot')
    args = parser.parse_args()

    print("Loading models...")
    models = load_models()

    if args.image:
        # Single image mode
        if not os.path.exists(args.image):
            print(f"Error: File not found: {args.image}")
            sys.exit(1)
        result = predict_pill(args.image, models)
        print_result(result)
        if not args.no_gui:
            visualize_result(result)
    else:
        # Interactive mode — keep asking for images
        print("\nPill Identifier — Interactive Mode")
        print("Enter image path (or 'q' to quit):\n")
        while True:
            img_path = input("Image path: ").strip().strip('"').strip("'")
            if img_path.lower() in ('q', 'quit', 'exit'):
                print("Goodbye!")
                break
            if not os.path.exists(img_path):
                print(f"  File not found: {img_path}")
                continue
            try:
                result = predict_pill(img_path, models)
                print_result(result)
                visualize_result(result)
            except Exception as e:
                print(f"  Error processing image: {e}")


if __name__ == '__main__':
    main()
