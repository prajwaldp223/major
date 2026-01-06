# Plate Detection Improvements

## Problem
The original implementation used YOLO model which is not trained specifically for number plates, resulting in poor detection accuracy. This caused OCR to fail because incorrect regions were being processed.

## Solution
Replaced YOLO-based detection with a **Computer Vision-based approach** specifically designed for number plate detection.

## Key Improvements

### 1. **Advanced Edge Detection**
- Uses **dual Canny edge detection** with adaptive thresholds
- Combines multiple edge detection methods for better coverage
- Applies morphological operations to connect broken edges

### 2. **Contour-Based Detection**
- Finds contours using `RETR_EXTERNAL` mode (better for rectangular objects)
- Analyzes top 15 candidates (increased from 10)
- Filters by:
  - **Area**: 0.5% to 40% of image size
  - **Aspect Ratio**: 1.2:1 to 6.5:1 (covers various plate formats)
  - **Edge Density**: Regions must have >10% edge density (plates have text = edges)
  - **Solidity**: Contours must be >70% solid (rectangular shapes)

### 3. **Multi-Scale Detection**
- Automatically tries detection at multiple scales (0.6x, 0.8x, 1.0x, 1.2x, 1.4x)
- Handles plates of different sizes in the same image
- Removes duplicate detections across scales

### 4. **Enhanced Preprocessing for OCR**
- **Noise reduction** using FastNlMeansDenoising
- **Automatic resizing** if plate is too small (<200px width)
- Multiple thresholding methods:
  - Adaptive thresholding (default)
  - Otsu's thresholding
  - Morphological gradient
- Better morphological operations for cleanup

### 5. **Improved Plate Validation**
- Checks edge density in detected regions (plates have high edge density due to text)
- Validates contour solidity (plates are typically solid rectangles)
- Combined confidence scoring based on multiple factors

## Technical Details

### Detection Pipeline:
1. **Preprocessing**: Bilateral filter to reduce noise while keeping edges
2. **Edge Detection**: Dual Canny with adaptive thresholds
3. **Morphology**: Dilation and closing to connect edges
4. **Contour Finding**: External contours sorted by area
5. **Filtering**: Area, aspect ratio, edge density, solidity
6. **Multi-scale**: Repeat at different scales if needed

### Preprocessing Pipeline:
1. **Grayscale conversion**
2. **Resize if too small** (min 200px width)
3. **Denoising** (FastNlMeansDenoising)
4. **Gaussian blur** for smoothing
5. **Adaptive thresholding** for binarization
6. **Morphological cleanup**

## Usage

The improved detection is now the **default method**. To use it:

```python
# Automatic CV-based detection (default)
detections = detector.detect_plates(image_path, use_cv=True)

# Or explicitly in code
detections = detector.detect_plates(image_path, conf_threshold=0.25, use_cv=True)
```

## Results

The improved detection:
- ✅ Works without custom-trained YOLO models
- ✅ Handles various plate sizes and formats
- ✅ More accurate region detection for OCR
- ✅ Better handles perspective distortion
- ✅ Validates detections using multiple criteria

## Fallback Options

If automatic detection fails:
1. Try multi-scale detection automatically
2. Manual crop selection option (when running interactively)
3. Can still use YOLO by setting `use_cv=False`


