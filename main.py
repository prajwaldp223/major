"""
Main Application: Vehicle Number Plate Detection and OCR Comparison
"""
import os
import cv2
import argparse
import numpy as np
from pathlib import Path
from plate_detector import PlateDetector
from ocr_engines import OCREngineManager
from comparison_matrix import EfficiencyMatrix


class VehiclePlateDetectionApp:
    """Main application class for vehicle plate detection and OCR"""
    
    def __init__(self, model_path: str = 'yolov11n.pt', google_api_key: str = None, google_credentials_path: str = None):
        """
        Initialize the application
        
        Args:
            model_path: Path to YOLO model weights
            google_api_key: Google Cloud Vision API key
            google_credentials_path: Path to Google Cloud credentials JSON file (alternative to API key)
        """
        print("Initializing Vehicle Number Plate Detection System...")
        print("Loading YOLO model...")
        self.detector = PlateDetector(model_path)
        
        print("Initializing OCR engines...")
        self.ocr_manager = OCREngineManager(google_api_key=google_api_key, google_credentials_path=google_credentials_path)
        
        print("Initializing efficiency matrix...")
        self.efficiency_matrix = EfficiencyMatrix()
        
        print("System ready!\n")
    
    def process_image(self, image_path: str, ground_truth: str = None, 
                     save_cropped: bool = True, save_detection: bool = True,
                     allow_manual_crop: bool = True):
        """
        Process a single image: detect plate, crop it, and run OCR
        
        Args:
            image_path: Path to input vehicle image
            ground_truth: Optional ground truth plate text for accuracy calculation
            save_cropped: Whether to save the cropped plate image
            save_detection: Whether to save the detection visualization
            
        Returns:
            Dictionary with detection and OCR results
        """
        print(f"\nProcessing image: {image_path}")
        print("-" * 80)
        
        # Step 1: Detect plates using improved CV method
        print("Step 1: Detecting number plates...")
        detections = self.detector.detect_plates(image_path, conf_threshold=0.25, use_cv=True)
        
        if not detections:
            print("⚠️  No plates detected in the image")
            if allow_manual_crop:
                print("Would you like to manually select the plate region? (y/n): ", end='')
                try:
                    response = input().strip().lower()
                    if response == 'y':
                        print("Opening image for manual selection...")
                        bbox = self.detector.manual_crop_selection(image_path)
                        if bbox:
                            best_detection = {'bbox': bbox, 'confidence': 1.0, 'class': -1}
                            detections = [best_detection]
                        else:
                            print("Manual selection cancelled.")
                            return None
                    else:
                        return None
                except:
                    return None
            else:
                return None
        
        print(f"✓ Found {len(detections)} plate(s)")
        for i, det in enumerate(detections, 1):
            print(f"  Plate {i}: Confidence = {det['confidence']:.2%}, "
                  f"BBox = {det['bbox']}")
        
        # Use the highest confidence detection
        best_detection = detections[0]
        
        # Step 2: Crop the plate
        print("\nStep 2: Cropping detected plate...")
        cropped_plate = self.detector.crop_plate(image_path, best_detection['bbox'], margin=10)
        
        # Validate cropped plate
        if cropped_plate is None or cropped_plate.size == 0:
            print("⚠️  Error: Cropped plate is empty or invalid")
            return None
        
        h, w = cropped_plate.shape[:2] if len(cropped_plate.shape) == 3 else cropped_plate.shape
        print(f"  Cropped plate size: {w}x{h} pixels")
        
        if w < 50 or h < 20:
            print(f"⚠️  Warning: Cropped plate is very small ({w}x{h}). OCR may have difficulty.")
        elif w < 100 or h < 40:
            print(f"⚠️  Warning: Cropped plate is small ({w}x{h}). Results may vary.")
        
        # Preprocess for better OCR
        processed_plate = self.detector.preprocess_plate(cropped_plate)
        
        # Save cropped plate
        if save_cropped:
            image_name = Path(image_path).stem
            cropped_path = f"outputs/cropped_{image_name}.jpg"
            processed_path = f"outputs/processed_{image_name}.jpg"
            os.makedirs("outputs", exist_ok=True)
            cv2.imwrite(cropped_path, cropped_plate)
            cv2.imwrite(processed_path, processed_plate)
            print(f"✓ Cropped plate saved to: {cropped_path}")
            print(f"✓ Processed plate saved to: {processed_path}")
        
        # Step 3: Run OCR on all engines
        print("\nStep 3: Running OCR engines...")
        print("  Running EasyOCR, Tesseract, and Google Vision...")
        ocr_results = self.ocr_manager.run_all_ocr(cropped_plate)
        
        # Display OCR results
        print("\n" + "="*80)
        print("OCR RESULTS")
        print("="*80)
        for engine_name, result in ocr_results.items():
            print(f"\n{engine_name}:")
            print(f"  Extracted Text: '{result['text']}'")
            print(f"  Processing Time: {result['time']:.4f} seconds")
        print("="*80)
        
        # Step 4: Add to efficiency matrix
        image_name = Path(image_path).name
        self.efficiency_matrix.add_result(image_name, ocr_results, ground_truth)
        
        # Step 5: Visualize detection
        if save_detection:
            image_name = Path(image_path).stem
            detection_path = f"outputs/detection_{image_name}.jpg"
            os.makedirs("outputs", exist_ok=True)
            self.detector.visualize_detection(image_path, detections, detection_path)
            print(f"\n✓ Detection visualization saved to: {detection_path}")
        
        # Return results
        return {
            'detections': detections,
            'cropped_plate': cropped_plate,
            'processed_plate': processed_plate,
            'ocr_results': ocr_results,
            'best_detection': best_detection
        }
    
    def process_directory(self, directory_path: str):
        """
        Process all images in a directory
        
        Args:
            directory_path: Path to directory containing vehicle images
        """
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        image_files = [
            str(f) for f in Path(directory_path).iterdir() 
            if f.suffix.lower() in image_extensions
        ]
        
        if not image_files:
            print(f"No image files found in {directory_path}")
            return
        
        print(f"Found {len(image_files)} image(s) to process\n")
        
        for image_path in image_files:
            try:
                self.process_image(image_path, allow_manual_crop=False)
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                continue
        
        # Generate final comparison
        print("\n" + "="*80)
        print("GENERATING FINAL COMPARISON MATRIX")
        print("="*80)
        self.efficiency_matrix.print_comparison_table()
        
        # Save plots and CSV
        os.makedirs("outputs", exist_ok=True)
        self.efficiency_matrix.plot_comparison("outputs/comparison_plot.png")
        self.efficiency_matrix.export_to_csv("outputs/comparison_results.csv")
    
    def interactive_mode(self):
        """Run in interactive mode - process images one by one"""
        print("\n" + "="*80)
        print("INTERACTIVE MODE")
        print("="*80)
        print("Enter image paths to process (or 'quit' to exit)")
        print("You can also enter ground truth text after the image path (optional)")
        print("Example: image.jpg ABC1234")
        print("-"*80)
        
        while True:
            try:
                user_input = input("\nEnter image path (or 'quit'/'q' to exit): ").strip()
                
                if user_input.lower() in ['quit', 'q', 'exit']:
                    break
                
                if not user_input:
                    continue
                
                # Parse input (image_path [ground_truth])
                parts = user_input.split(maxsplit=1)
                image_path = parts[0]
                ground_truth = parts[1] if len(parts) > 1 else None
                
                if not os.path.exists(image_path):
                    print(f"❌ File not found: {image_path}")
                    continue
                
                # Process the image
                result = self.process_image(image_path, ground_truth)
                
                if result:
                    # Display cropped plate
                    print("\nDisplaying cropped plate (press any key to close)...")
                    cv2.imshow("Cropped Plate", result['cropped_plate'])
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
                
            except KeyboardInterrupt:
                print("\n\nExiting...")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
        
        # Generate final comparison
        if self.efficiency_matrix.results_history:
            print("\n" + "="*80)
            print("GENERATING FINAL COMPARISON MATRIX")
            print("="*80)
            self.efficiency_matrix.print_comparison_table()
            
            os.makedirs("outputs", exist_ok=True)
            self.efficiency_matrix.plot_comparison("outputs/comparison_plot.png")
            self.efficiency_matrix.export_to_csv("outputs/comparison_results.csv")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Vehicle Number Plate Detection and OCR Comparison System'
    )
    parser.add_argument(
        '--image', '-i',
        type=str,
        help='Path to input vehicle image'
    )
    parser.add_argument(
        '--directory', '-d',
        type=str,
        help='Path to directory containing vehicle images'
    )
    parser.add_argument(
        '--model', '-m',
        type=str,
        default='yolov11n.pt',
        help='Path to YOLO model weights (default: yolov11n.pt)'
    )
    parser.add_argument(
        '--google-api-key',
        type=str,
        help='Google Cloud Vision API key'
    )
    parser.add_argument(
        '--google-credentials',
        type=str,
        help='Path to Google Cloud credentials JSON file (alternative to API key)'
    )
    parser.add_argument(
        '--ground-truth', '-gt',
        type=str,
        help='Ground truth plate text (for accuracy calculation)'
    )
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Run in interactive mode'
    )
    
    args = parser.parse_args()
    
    # Initialize app
    app = VehiclePlateDetectionApp(
        model_path=args.model,
        google_api_key=args.google_api_key,
        google_credentials_path=args.google_credentials
    )
    
    # Process based on arguments
    if args.interactive:
        app.interactive_mode()
    elif args.image:
        app.process_image(args.image, args.ground_truth)
        app.efficiency_matrix.print_comparison_table()
    elif args.directory:
        app.process_directory(args.directory)
    else:
        # Default to interactive mode
        print("No input specified. Starting interactive mode...")
        app.interactive_mode()


if __name__ == "__main__":
    main()

