# Quick Start Guide

## Installation Steps

### 1. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 2. Install Tesseract OCR

**Windows:**
- Download from: https://github.com/UB-Mannheim/tesseract/wiki
- Install and add to PATH

**Linux:**
```bash
sudo apt-get install tesseract-ocr
```

**macOS:**
```bash
brew install tesseract
```

### 3. (Optional) Set up Google Cloud Vision
- Create Google Cloud account
- Enable Vision API
- Download credentials JSON file

## Running the Application

### Interactive Mode (Recommended)
```bash
python main.py --interactive
```

In interactive mode:
- Enter image path when prompted
- Optionally provide ground truth text (e.g., `image.jpg ABC1234`)
- If no plate is detected, you can manually select it
- View OCR results from all three engines

### Single Image
```bash
python main.py --image vehicle.jpg
```

With ground truth:
```bash
python main.py --image vehicle.jpg --ground-truth "ABC1234"
```

### Batch Processing
```bash
python main.py --directory images_folder/
```

## Understanding the Output

The system generates:

1. **Detection Visualization**: Shows bounding boxes around detected plates
2. **Cropped Plate**: The extracted plate region
3. **Processed Plate**: Preprocessed version optimized for OCR
4. **OCR Results**: Text extracted by each engine:
   - EasyOCR
   - Tesseract OCR
   - Google Vision OCR
5. **Comparison Matrix**: Time and accuracy comparison
6. **Plot**: Visual comparison of performance

## Important Notes

⚠️ **For Best Results:**
- Use a custom-trained YOLO model for number plate detection
- The default model is for general object detection and may not detect plates accurately
- Train your own model or use a pre-trained number plate detection model

## Troubleshooting

**Tesseract not found:**
- Verify Tesseract is installed and in PATH
- Windows: Check installation path

**No plates detected:**
- Use manual crop selection (press 'y' when prompted)
- Try adjusting confidence threshold
- Use a custom-trained model

**Google Vision errors:**
- Check credentials file path
- Verify API is enabled
- Check internet connection

## Example Output Structure

```
outputs/
├── cropped_image1.jpg      # Cropped plate
├── processed_image1.jpg    # Preprocessed plate
├── detection_image1.jpg    # Detection visualization
├── comparison_plot.png     # Performance comparison
└── comparison_results.csv  # Detailed results
```

