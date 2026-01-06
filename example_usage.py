"""
Example usage script for Vehicle Number Plate Detection System
"""
from main import VehiclePlateDetectionApp
import os


def example_single_image():
    """Example: Process a single image"""
    print("="*80)
    print("EXAMPLE 1: Single Image Processing")
    print("="*80)
    
    # Initialize the app
    app = VehiclePlateDetectionApp()
    
    # Process an image (replace with your image path)
    image_path = "test_image.jpg"  # Change this to your image path
    
    if os.path.exists(image_path):
        # Process with ground truth (optional)
        result = app.process_image(
            image_path, 
            ground_truth="ABC1234",  # Optional: provide ground truth for accuracy
            save_cropped=True,
            save_detection=True
        )
        
        if result:
            print("\n✓ Processing completed successfully!")
            print("\nOCR Results Summary:")
            for engine, ocr_result in result['ocr_results'].items():
                print(f"  {engine}: {ocr_result['text']} ({ocr_result['time']:.4f}s)")
    else:
        print(f"Image not found: {image_path}")
        print("Please update the image_path variable with a valid image file.")


def example_multiple_images():
    """Example: Process multiple images from a directory"""
    print("\n" + "="*80)
    print("EXAMPLE 2: Batch Processing")
    print("="*80)
    
    # Initialize the app
    app = VehiclePlateDetectionApp()
    
    # Process all images in a directory
    directory_path = "test_images/"  # Change this to your directory path
    
    if os.path.exists(directory_path):
        app.process_directory(directory_path)
        print("\n✓ Batch processing completed!")
    else:
        print(f"Directory not found: {directory_path}")
        print("Please create the directory and add images, or update the directory_path variable.")


def example_with_google_vision():
    """Example: Using Google Vision OCR"""
    print("\n" + "="*80)
    print("EXAMPLE 3: With Google Vision API")
    print("="*80)
    
    # Initialize with Google credentials
    google_creds = "path/to/google-credentials.json"  # Update this path
    
    if os.path.exists(google_creds):
        app = VehiclePlateDetectionApp(google_credentials_path=google_creds)
        
        image_path = "test_image.jpg"
        if os.path.exists(image_path):
            result = app.process_image(image_path, ground_truth="ABC1234")
            
            if result:
                print("\n✓ Processing with Google Vision completed!")
        else:
            print(f"Image not found: {image_path}")
    else:
        print(f"Google credentials not found: {google_creds}")
        print("Skipping Google Vision example.")


def example_with_custom_model():
    """Example: Using a custom trained YOLO model"""
    print("\n" + "="*80)
    print("EXAMPLE 4: Custom YOLO Model")
    print("="*80)
    
    custom_model_path = "custom_plate_model.pt"  # Update this path
    
    if os.path.exists(custom_model_path):
        app = VehiclePlateDetectionApp(model_path=custom_model_path)
        
        image_path = "test_image.jpg"
        if os.path.exists(image_path):
            result = app.process_image(image_path)
            
            if result:
                print("\n✓ Processing with custom model completed!")
        else:
            print(f"Image not found: {image_path}")
    else:
        print(f"Custom model not found: {custom_model_path}")
        print("Using default model instead...")
        app = VehiclePlateDetectionApp()
        print("You can train a custom model for better accuracy.")


if __name__ == "__main__":
    print("\n" + "="*80)
    print("VEHICLE NUMBER PLATE DETECTION - EXAMPLE USAGE")
    print("="*80)
    print("\nThese examples demonstrate different usage scenarios.")
    print("Update the file paths before running.\n")
    
    # Run examples (comment out the ones you don't want to run)
    try:
        example_single_image()
        # example_multiple_images()
        # example_with_google_vision()
        # example_with_custom_model()
        
        print("\n" + "="*80)
        print("For interactive mode, run: python main.py --interactive")
        print("="*80)
        
    except Exception as e:
        print(f"\nError: {e}")
        print("\nMake sure you have:")
        print("1. Installed all requirements: pip install -r requirements.txt")
        print("2. Installed Tesseract OCR")
        print("3. Updated the file paths in this script")

