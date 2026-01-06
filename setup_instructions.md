# Setup Instructions

## Quick Start

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Install Tesseract OCR:**
   - **Windows**: Download installer from https://github.com/UB-Mannheim/tesseract/wiki
   - **Linux**: `sudo apt-get install tesseract-ocr`
   - **macOS**: `brew install tesseract`

3. **Run the application:**
   ```bash
   python main.py --interactive
   ```

## For Better Detection Accuracy

The default YOLO model is trained for general object detection. For better number plate detection:

1. **Train a custom YOLO model:**
   - Collect number plate images
   - Annotate them (using tools like LabelImg)
   - Train using Ultralytics YOLO
   - Use the trained model: `python main.py --image vehicle.jpg --model your_model.pt`

2. **Or use a pre-trained number plate detection model:**
   - Download from Ultralytics Hub or other sources
   - Use with: `python main.py --image vehicle.jpg --model number_plate_model.pt`

## Google Cloud Vision Setup (Optional)

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project or select existing
3. Enable Vision API
4. Create Service Account
5. Download JSON credentials
6. Use: `python main.py --image vehicle.jpg --google-credentials path/to/credentials.json`

## Example Usage

```bash
# Interactive mode
python main.py --interactive

# Single image
python main.py --image car.jpg --ground-truth "ABC1234"

# Directory of images
python main.py --directory images/

# With custom model
python main.py --image car.jpg --model custom_plate_model.pt
```

