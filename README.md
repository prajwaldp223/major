# Vehicle Number Plate Detection and OCR Comparison System

A comprehensive system for detecting vehicle number plates using YOLOv11 and comparing OCR results from multiple engines (EasyOCR, Tesseract OCR, and Google Vision OCR).

## Features

- **Number Plate Detection**: Uses YOLOv11 (or YOLOv8) for accurate vehicle plate detection
- **Multi-Engine OCR**: Supports three OCR engines:
  - EasyOCR
  - Tesseract OCR
  - Google Cloud Vision OCR
- **Comparative Analysis**: Generates efficiency matrix comparing time and accuracy metrics
- **Image Processing**: Automatic plate cropping and preprocessing for optimal OCR results
- **Visualization**: Saves detection visualizations and comparison plots

## Prerequisites

- Python 3.8 or higher
- Tesseract OCR installed on your system
  - **Windows**: Download from [GitHub](https://github.com/UB-Mannheim/tesseract/wiki)
  - **Linux**: `sudo apt-get install tesseract-ocr`
  - **macOS**: `brew install tesseract`

### Google Cloud Vision Setup (Optional)

1. Create a Google Cloud project
2. Enable the Vision API
3. Create a service account and download credentials JSON file
4. Set the path to credentials file when running the application

## Installation

1. Clone or download this repository

2. Install Python dependencies:
```bash
pip install -r requirements.txt
```

3. Install Tesseract OCR (see Prerequisites above)

4. (Optional) For Google Vision OCR:
   - Set up Google Cloud credentials
   - Provide the credentials path when running the application

## Usage

### Interactive Mode (Recommended)

Run the application in interactive mode to process images one by one:

```bash
python main.py --interactive
```

Or simply:
```bash
python main.py
```

### Process a Single Image

```bash
python main.py --image path/to/vehicle_image.jpg
```

With ground truth (for accuracy calculation):
```bash
python main.py --image path/to/vehicle_image.jpg --ground-truth "ABC1234"
```

### Process a Directory of Images

```bash
python main.py --directory path/to/images/
```

### With Google Cloud Credentials

```bash
python main.py --image vehicle.jpg --google-credentials path/to/credentials.json
```

### Custom YOLO Model

If you have a custom trained YOLO model for number plate detection:

```bash
python main.py --image vehicle.jpg --model path/to/custom_model.pt
```

## Command Line Arguments

- `--image`, `-i`: Path to input vehicle image
- `--directory`, `-d`: Path to directory containing vehicle images
- `--model`, `-m`: Path to YOLO model weights (default: yolov11n.pt)
- `--google-credentials`: Path to Google Cloud credentials JSON file
- `--ground-truth`, `-gt`: Ground truth plate text for accuracy calculation
- `--interactive`: Run in interactive mode

## Output

The system generates several outputs in the `outputs/` directory:

1. **Cropped Plate Images**: `cropped_<image_name>.jpg`
2. **Processed Plate Images**: `processed_<image_name>.jpg` (preprocessed for OCR)
3. **Detection Visualizations**: `detection_<image_name>.jpg` (with bounding boxes)
4. **Comparison Plot**: `comparison_plot.png` (time and accuracy comparison)
5. **Results CSV**: `comparison_results.csv` (detailed comparison matrix)

## Example Output

```
OCR RESULTS
================================================================================

EasyOCR:
  Extracted Text: 'ABC 1234'
  Processing Time: 0.5234 seconds

Tesseract:
  Extracted Text: 'ABC1234'
  Processing Time: 0.1234 seconds

Google Vision:
  Extracted Text: 'ABC-1234'
  Processing Time: 1.2345 seconds
```

## Project Structure

```
.
├── main.py                 # Main application script
├── plate_detector.py      # YOLO-based plate detection module
├── ocr_engines.py         # OCR engine implementations
├── comparison_matrix.py   # Efficiency matrix and comparison module
├── requirements.txt       # Python dependencies
├── README.md             # This file
└── outputs/              # Generated output files (created automatically)
```

## Notes

1. **YOLO Model**: The default model (`yolov11n.pt` or `yolov8n.pt`) is a general object detection model. For best results, train a custom YOLO model specifically for number plate detection.

2. **Google Vision API**: Requires internet connection and valid credentials. The system will continue to work with EasyOCR and Tesseract if Google Vision is unavailable.

3. **Accuracy Calculation**: Ground truth text is optional but recommended for generating accuracy metrics in the comparison matrix.

4. **Image Formats**: Supports common image formats (JPG, PNG, BMP, TIFF).

## Troubleshooting

### Tesseract Not Found
- Ensure Tesseract is installed and added to PATH
- On Windows, you may need to set the path: `pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'`

### Google Vision API Errors
- Verify your credentials file is valid
- Check that Vision API is enabled in your Google Cloud project
- Ensure you have sufficient quota

### No Plates Detected
- Try adjusting the confidence threshold in `plate_detector.py`
- Use a custom trained YOLO model for better detection accuracy
- Ensure images have clear, visible number plates

## License

This project is open source and available for use.

## Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.

