"""
Vehicle Number Plate Detection using YOLOv11
"""
import cv2
import numpy as np
from ultralytics import YOLO
from typing import Tuple, List, Optional


class PlateDetector:
    """Detects vehicle number plates using YOLOv11"""
    
    def __init__(self, model_path: str = 'yolov11n.pt'):
        """
        Initialize the plate detector
        
        Args:
            model_path: Path to YOLO model weights. For custom trained model, 
                       provide path. Default uses pretrained YOLOv11n.
        """
        # Load YOLO model - using YOLOv11 (or YOLOv8 which ultralytics supports)
        # Note: For number plate detection, you may need a custom trained model
        # This example uses a general YOLO model and filters for license plates
        try:
            self.model = YOLO(model_path)
        except:
            # Fallback to YOLOv8 if YOLOv11 is not available
            self.model = YOLO('yolov8n.pt')
    
    def detect_plates_cv(self, image: np.ndarray) -> List[dict]:
        """
        Detect number plates using computer vision techniques (edge detection, contours)
        
        Args:
            image: Input image as numpy array
            
        Returns:
            List of detected plates with bounding boxes
        """
        detected_plates = []
        
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply bilateral filter to reduce noise while keeping edges sharp
        gray = cv2.bilateralFilter(gray, 11, 17, 17)
        
        # Apply adaptive thresholding
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Try multiple edge detection methods
        # Method 1: Canny with adaptive thresholds
        v = np.median(gray)
        lower = int(max(0, (1.0 - 0.33) * v))
        upper = int(min(255, (1.0 + 0.33) * v))
        edged1 = cv2.Canny(gray, lower, upper)
        
        # Method 2: Standard Canny
        edged2 = cv2.Canny(gray, 50, 200)
        
        # Combine both edge maps
        edged = cv2.bitwise_or(edged1, edged2)
        
        # Apply morphological operations to connect edges
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edged = cv2.dilate(edged, kernel, iterations=3)
        edged = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel, iterations=3)
        
        # Find contours using external retrieval mode (better for rectangular objects)
        contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]  # Check more candidates
        
        h, w = image.shape[:2]
        min_area = (w * h) * 0.005  # At least 0.5% of image (more lenient)
        max_area = (w * h) * 0.4   # At most 40% of image
        
        # Plate aspect ratios (typically between 1.5:1 and 6:1)
        # Made more lenient to catch various plate formats
        min_aspect = 1.2
        max_aspect = 6.5
        
        for contour in contours:
            # Approximate contour
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
            
            # Get bounding rectangle
            x, y, width, height = cv2.boundingRect(approx)
            area = width * height
            
            # Filter by area
            if area < min_area or area > max_area:
                continue
            
            # Calculate aspect ratio
            aspect_ratio = width / float(height) if height > 0 else 0
            
            # Filter by aspect ratio
            if aspect_ratio < min_aspect or aspect_ratio > max_aspect:
                continue
            
            # Check if it's roughly rectangular (4 corners or rectangle-like)
            # Plates don't always have perfect 4 corners due to perspective
            if len(approx) >= 4 or (width > 50 and height > 20):  # Minimum size check
                # Additional validation: check if the region has high edge density
                # (plates have lots of text, so lots of edges)
                roi = gray[y:y+height, x:x+width]
                if roi.size > 0:
                    roi_edges = cv2.Canny(roi, 50, 150)
                    edge_density = np.sum(roi_edges > 0) / float(roi.size)
                    
                    # Plates should have significant edge density (text creates edges)
                    if edge_density > 0.1:  # At least 10% of region should have edges
                        # Calculate solidity (how "filled" the contour is)
                        hull = cv2.convexHull(contour)
                        hull_area = cv2.contourArea(hull)
                        if hull_area > 0:
                            solidity = area / float(hull_area)
                            
                            # Plates are typically solid rectangles
                            if solidity > 0.7:
                                confidence = min(1.0, (area / max_area) * solidity * edge_density * 10)
                                detected_plates.append({
                                    'bbox': [x, y, x + width, y + height],
                                    'confidence': confidence,
                                    'class': -1
                                })
        
        # Sort by area (largest first, as they're more likely to be plates)
        detected_plates.sort(key=lambda x: (x['bbox'][2] - x['bbox'][0]) * (x['bbox'][3] - x['bbox'][1]), reverse=True)
        
        return detected_plates
    
    def detect_plates(self, image_path: str, conf_threshold: float = 0.25, use_cv: bool = True) -> List[dict]:
        """
        Detect number plates in an image
        
        Args:
            image_path: Path to input image
            conf_threshold: Confidence threshold for detection
            use_cv: If True, use computer vision method. If False, try YOLO first then fallback to CV
            
        Returns:
            List of detected plates with bounding boxes and confidence scores
        """
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image from {image_path}")
        
        detected_plates = []
        
        # Try computer vision method first (recommended for number plates)
        if use_cv:
            # Try CV method with different preprocessing
            detected_plates = self.detect_plates_cv(image)
            
            # If no detections, try with different parameters
            if not detected_plates:
                # Try with edge detection on different scales
                detected_plates = self.detect_plates_multiscale(image)
        else:
            # Try YOLO first
            try:
                results = self.model(image, conf=conf_threshold)
                
                for result in results:
                    boxes = result.boxes
                    for i, box in enumerate(boxes):
                        # Get bounding box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = box.conf[0].cpu().numpy()
                        cls = int(box.cls[0].cpu().numpy())
                        
                        detected_plates.append({
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'confidence': float(confidence),
                            'class': cls
                        })
            except:
                pass
            
            # If YOLO fails or returns nothing, use CV method
            if not detected_plates:
                detected_plates = self.detect_plates_cv(image)
        
        # Filter by confidence threshold
        detected_plates = [p for p in detected_plates if p['confidence'] >= conf_threshold]
        
        # Sort by confidence (highest first)
        detected_plates.sort(key=lambda x: x['confidence'], reverse=True)
        
        return detected_plates
    
    def detect_plates_multiscale(self, image: np.ndarray) -> List[dict]:
        """
        Multi-scale plate detection - tries detection at different image scales
        
        Args:
            image: Input image as numpy array
            
        Returns:
            List of detected plates
        """
        detected_plates = []
        scales = [1.0, 0.8, 1.2, 0.6, 1.4]  # Try different scales
        
        original_h, original_w = image.shape[:2]
        
        for scale in scales:
            if scale != 1.0:
                new_w = int(original_w * scale)
                new_h = int(original_h * scale)
                scaled_image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
            else:
                scaled_image = image.copy()
            
            # Detect plates at this scale
            plates = self.detect_plates_cv(scaled_image)
            
            # Scale bounding boxes back to original size
            for plate in plates:
                if scale != 1.0:
                    plate['bbox'] = [
                        int(plate['bbox'][0] / scale),
                        int(plate['bbox'][1] / scale),
                        int(plate['bbox'][2] / scale),
                        int(plate['bbox'][3] / scale)
                    ]
                detected_plates.append(plate)
        
        # Remove duplicates (plates detected at multiple scales)
        if detected_plates:
            # Group similar bounding boxes
            unique_plates = []
            for plate in detected_plates:
                is_duplicate = False
                x1, y1, x2, y2 = plate['bbox']
                
                for existing in unique_plates:
                    ex1, ey1, ex2, ey2 = existing['bbox']
                    # Check if overlapping significantly
                    overlap_x = max(0, min(x2, ex2) - max(x1, ex1))
                    overlap_y = max(0, min(y2, ey2) - max(y1, ey1))
                    overlap_area = overlap_x * overlap_y
                    
                    area1 = (x2 - x1) * (y2 - y1)
                    area2 = (ex2 - ex1) * (ey2 - ey1)
                    min_area = min(area1, area2)
                    
                    if min_area > 0 and overlap_area / min_area > 0.5:
                        is_duplicate = True
                        # Keep the one with higher confidence
                        if plate['confidence'] > existing['confidence']:
                            unique_plates.remove(existing)
                            unique_plates.append(plate)
                        break
                
                if not is_duplicate:
                    unique_plates.append(plate)
            
            detected_plates = unique_plates
        
        # Sort by area
        detected_plates.sort(key=lambda x: (x['bbox'][2] - x['bbox'][0]) * (x['bbox'][3] - x['bbox'][1]), reverse=True)
        
        return detected_plates
    
    def crop_plate(self, image_path: str, bbox: List[int], margin: int = 10) -> np.ndarray:
        """
        Crop the detected plate region from the image
        
        Args:
            image_path: Path to input image
            bbox: Bounding box coordinates [x1, y1, x2, y2]
            margin: Additional margin around the plate (pixels)
            
        Returns:
            Cropped plate image
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image from {image_path}")
        
        h, w = image.shape[:2]
        x1, y1, x2, y2 = bbox
        
        # Add margin and ensure within image bounds
        x1 = max(0, x1 - margin)
        y1 = max(0, y1 - margin)
        x2 = min(w, x2 + margin)
        y2 = min(h, y2 + margin)
        
        # Crop the plate region
        cropped = image[y1:y2, x1:x2]
        
        return cropped
    
    def preprocess_plate(self, plate_image: np.ndarray) -> np.ndarray:
        """
        Preprocess the cropped plate image for better OCR results
        
        Args:
            plate_image: Cropped plate image
            
        Returns:
            Preprocessed image
        """
        # Check if image is valid
        if plate_image is None or plate_image.size == 0:
            return plate_image
        
        # Convert to grayscale
        if len(plate_image.shape) == 3:
            gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = plate_image.copy()
        
        # Resize if too small (OCR works better with larger images)
        h, w = gray.shape
        if w < 200 or h < 50:
            scale = max(200.0 / w, 50.0 / h)
            new_w, new_h = int(w * scale), int(h * scale)
            gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        # Apply noise reduction
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        
        # Apply Gaussian blur for smoothing
        blurred = cv2.GaussianBlur(denoised, (3, 3), 0)
        
        # Try multiple preprocessing approaches and return the best
        
        # Method 1: Adaptive thresholding
        thresh1 = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Method 2: Otsu's thresholding
        _, thresh2 = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Method 3: Morphological gradient
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        gradient = cv2.morphologyEx(blurred, cv2.MORPH_GRADIENT, kernel)
        _, thresh3 = cv2.threshold(gradient, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Apply morphological operations to clean up
        kernel_clean = np.ones((2, 2), np.uint8)
        thresh1 = cv2.morphologyEx(thresh1, cv2.MORPH_CLOSE, kernel_clean)
        thresh2 = cv2.morphologyEx(thresh2, cv2.MORPH_CLOSE, kernel_clean)
        
        # Return adaptive threshold as default (works well for most plates)
        return thresh1
    
    def visualize_detection(self, image_path: str, detections: List[dict], 
                           output_path: Optional[str] = None) -> np.ndarray:
        """
        Visualize detected plates on the image
        
        Args:
            image_path: Path to input image
            detections: List of detected plates
            output_path: Optional path to save visualized image
            
        Returns:
            Image with bounding boxes drawn
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image from {image_path}")
        
        # Draw bounding boxes
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            conf = det['confidence']
            
            # Draw rectangle
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw confidence score
            label = f"Plate: {conf:.2f}"
            cv2.putText(image, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        if output_path:
            cv2.imwrite(output_path, image)
        
        return image
    
    def manual_crop_selection(self, image_path: str) -> Optional[List[int]]:
        """
        Allow user to manually select plate region by clicking and dragging
        
        Args:
            image_path: Path to input image
            
        Returns:
            Bounding box coordinates [x1, y1, x2, y2] or None if cancelled
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image from {image_path}")
        
        # Create a copy for drawing
        display_image = image.copy()
        drawing = False
        ix, iy = -1, -1
        fx, fy = -1, -1
        
        def mouse_callback(event, x, y, flags, param):
            nonlocal ix, iy, fx, fy, drawing, display_image
            
            if event == cv2.EVENT_LBUTTONDOWN:
                drawing = True
                ix, iy = x, y
                display_image = image.copy()
            
            elif event == cv2.EVENT_MOUSEMOVE:
                if drawing:
                    display_image = image.copy()
                    cv2.rectangle(display_image, (ix, iy), (x, y), (0, 255, 0), 2)
            
            elif event == cv2.EVENT_LBUTTONUP:
                drawing = False
                fx, fy = x, y
                cv2.rectangle(display_image, (ix, iy), (fx, fy), (0, 255, 0), 2)
                cv2.imshow('Select Plate Region', display_image)
        
        # Resize image if too large for display
        h, w = image.shape[:2]
        max_display_size = 1200
        if w > max_display_size or h > max_display_size:
            scale = max_display_size / max(w, h)
            new_w, new_h = int(w * scale), int(h * scale)
            display_image = cv2.resize(image, (new_w, new_h))
        else:
            display_image = image.copy()
            scale = 1.0
        
        cv2.imshow('Select Plate Region', display_image)
        cv2.setMouseCallback('Select Plate Region', mouse_callback)
        
        print("\nInstructions:")
        print("- Click and drag to select the number plate region")
        print("- Press 'Enter' to confirm selection")
        print("- Press 'Esc' or 'q' to cancel")
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == 13:  # Enter key
                if ix != -1 and iy != -1 and fx != -1 and fy != -1:
                    # Scale coordinates back if image was resized
                    if scale != 1.0:
                        ix, iy = int(ix / scale), int(iy / scale)
                        fx, fy = int(fx / scale), int(fy / scale)
                    
                    # Ensure proper ordering
                    x1, x2 = min(ix, fx), max(ix, fx)
                    y1, y2 = min(iy, fy), max(iy, fy)
                    cv2.destroyAllWindows()
                    return [x1, y1, x2, y2]
            elif key == 27 or key == ord('q'):  # Esc or 'q'
                cv2.destroyAllWindows()
                return None
        
        cv2.destroyAllWindows()
        return None

