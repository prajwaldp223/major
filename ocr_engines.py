"""
OCR Engines: EasyOCR, Tesseract OCR, and Google Vision OCR
"""
import time
import cv2
import numpy as np
from typing import Dict, Tuple, Optional, List
import easyocr
import pytesseract
from PIL import Image
import io
import base64
import requests
import json
import os
import platform

# Auto-detect Tesseract path on Windows
def find_tesseract_path():
    """Find Tesseract installation path"""
    if platform.system() == "Windows":
        possible_paths = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            r"C:\Users\{}\AppData\Local\Tesseract-OCR\tesseract.exe".format(os.getenv('USERNAME', '')),
        ]
        for path in possible_paths:
            if os.path.exists(path):
                return path
    return None

# Set Tesseract path if found
tesseract_path = find_tesseract_path()
if tesseract_path:
    pytesseract.pytesseract.tesseract_cmd = tesseract_path
    print(f"[OK] Tesseract found at: {tesseract_path}")
else:
    # Try to use system PATH
    try:
        pytesseract.get_tesseract_version()
        print("[OK] Tesseract found in system PATH")
    except:
        print("[WARNING] Tesseract not found. Please install Tesseract OCR or set pytesseract.pytesseract.tesseract_cmd")

# Google Vision API Key (can be set via environment variable or passed directly)
GOOGLE_VISION_API_KEY = "AIzaSyAKqDyipZ7u97oavbbFdTk7lGPmPCryDx4"
GOOGLE_VISION_AVAILABLE = True

# Verify API key is set
if not GOOGLE_VISION_API_KEY:
    print("[WARNING] Google Vision API key not set!")
else:
    print(f"[OK] Google Vision API key configured: {GOOGLE_VISION_API_KEY[:20]}...")


class EasyOCREngine:
    """EasyOCR engine for text recognition"""
    
    def __init__(self, languages: list = ['en']):
        """Initialize EasyOCR reader"""
        self.reader = easyocr.Reader(languages, gpu=False)
    
    def extract_text(self, image: np.ndarray) -> Tuple[str, float]:
        """
        Extract text from image using EasyOCR
        
        Args:
            image: Input image (numpy array)
            
        Returns:
            Tuple of (extracted_text, processing_time)
        """
        start_time = time.time()
        
        # Validate input
        if image is None or image.size == 0:
            return "", time.time() - start_time
        
        # Convert BGR to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB) if len(image.shape) == 2 else image
        
        # Ensure minimum size for better OCR
        h, w = image_rgb.shape[:2]
        if w < 200 or h < 50:
            scale = max(200.0 / w, 50.0 / h)
            new_w, new_h = int(w * scale), int(h * scale)
            image_rgb = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        # Try multiple preprocessing approaches
        images_to_try = []
        
        # 1. Original image
        images_to_try.append(("original", image_rgb))
        
        # 2. Enhanced contrast
        if len(image_rgb.shape) == 3:
            gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        else:
            gray = image_rgb
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
        images_to_try.append(("enhanced", enhanced_rgb))
        
        # 3. Denoised
        denoised = cv2.fastNlMeansDenoisingColored(image_rgb, None, 10, 10, 7, 21)
        images_to_try.append(("denoised", denoised))
        
        all_results = []
        
        for method_name, img_to_process in images_to_try:
            try:
                # Run OCR
                results = self.reader.readtext(img_to_process, paragraph=False)
                
                # Collect text with confidence
                for detection in results:
                    bbox, text, confidence = detection
                    # Lower confidence threshold, but filter later
                    if confidence > 0.3:  # More lenient threshold
                        # Clean text
                        cleaned = ''.join(c if c.isalnum() or c.isspace() or c in '-.' else ' ' for c in text)
                        cleaned = ' '.join(cleaned.split()).strip()
                        if len(cleaned) >= 2:  # At least 2 characters
                            all_results.append((cleaned, confidence, method_name))
            except Exception as e:
                continue
        
        # Sort by confidence and get best results
        if all_results:
            all_results.sort(key=lambda x: x[1], reverse=True)
            # Combine results, preferring high confidence
            text_parts = []
            seen_texts = set()
            for text, conf, method in all_results:
                # Avoid duplicates
                text_lower = text.replace(' ', '').upper()
                if text_lower not in seen_texts and conf > 0.4:
                    text_parts.append(text)
                    seen_texts.add(text_lower)
            
            if text_parts:
                extracted_text = ' '.join(text_parts).strip()
            else:
                # Use highest confidence even if below threshold
                extracted_text = all_results[0][0] if all_results else ""
        else:
            extracted_text = ""
        
        processing_time = time.time() - start_time
        return extracted_text, processing_time


class TesseractOCREngine:
    """Tesseract OCR engine for text recognition"""
    
    def __init__(self, config: str = None):
        """
        Initialize Tesseract OCR
        
        Args:
            config: Tesseract configuration string (optional)
        """
        self.config = config
    
    def preprocess_for_tesseract(self, image: np.ndarray) -> List[np.ndarray]:
        """
        Preprocess image for better Tesseract OCR results
        
        Args:
            image: Input image (numpy array)
            
        Returns:
            List of preprocessed images to try
        """
        preprocessed_images = []
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Ensure minimum size for OCR
        h, w = gray.shape
        if w < 200 or h < 50:
            scale = max(200.0 / w, 50.0 / h)
            new_w, new_h = int(w * scale), int(h * scale)
            gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        # Method 1: Original grayscale
        preprocessed_images.append(gray)
        
        # Method 2: Denoised
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        preprocessed_images.append(denoised)
        
        # Method 3: Adaptive threshold
        adaptive_thresh = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        preprocessed_images.append(adaptive_thresh)
        
        # Method 4: Otsu threshold
        _, otsu_thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        preprocessed_images.append(otsu_thresh)
        
        # Method 5: Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        morph = cv2.morphologyEx(adaptive_thresh, cv2.MORPH_CLOSE, kernel)
        preprocessed_images.append(morph)
        
        # Method 6: Increased contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        preprocessed_images.append(enhanced)
        
        return preprocessed_images
    
    def extract_text(self, image: np.ndarray) -> Tuple[str, float]:
        """
        Extract text from image using Tesseract OCR
        
        Args:
            image: Input image (numpy array)
            
        Returns:
            Tuple of (extracted_text, processing_time)
        """
        start_time = time.time()
        
        # Validate input image
        if image is None or image.size == 0:
            print("[Tesseract] Warning: Empty or invalid image provided")
            return "", time.time() - start_time
        
        # Check image dimensions
        if len(image.shape) == 3:
            h, w = image.shape[:2]
        else:
            h, w = image.shape
        
        if w < 10 or h < 10:
            print(f"[Tesseract] Warning: Image too small: {w}x{h}")
            return "", time.time() - start_time
        
        # First, try the original image directly (best quality)
        all_results = []
        
        # Convert original to PIL
        try:
            if len(image.shape) == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            orig_pil = Image.fromarray(image_rgb)
            
            # Try original image with simple PSM modes first
            simple_psm_modes = ['--psm 7', '--psm 8', '--psm 6', '--psm 11']
            for psm in simple_psm_modes:
                try:
                    text = pytesseract.image_to_string(orig_pil, config=psm).strip()
                    if text and len(text) > 0:
                        all_results.append((text, len(text)))
                        break  # Found something, try preprocessed for better results
                except Exception as e:
                    pass
        except Exception as e:
            print(f"[Tesseract] Error processing original image: {e}")
        
        # If we got results from original, still try preprocessed for better accuracy
        # Get preprocessed images
        try:
            preprocessed_images = self.preprocess_for_tesseract(image)
        except Exception as e:
            print(f"[Tesseract] Error in preprocessing: {e}")
            preprocessed_images = []
        
        # Try multiple PSM modes with preprocessed images
        psm_modes = [
            '--psm 7',  # Single text line
            '--psm 8',  # Single word
            '--psm 6',  # Single uniform block of text
            '--psm 11', # Sparse text
            '--psm 12', # Sparse text with OSD
            '--psm 13', # Raw line
        ]
        
        for preprocessed_img in preprocessed_images:
            for psm in psm_modes:
                try:
                    # Ensure image is valid
                    if preprocessed_img is None or preprocessed_img.size == 0:
                        continue
                    
                    pil_image = Image.fromarray(preprocessed_img)
                    
                    # Try with whitelist
                    config_whitelist = f'{psm} -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
                    text1 = pytesseract.image_to_string(pil_image, config=config_whitelist).strip()
                    if text1 and len(text1) > 0:
                        all_results.append((text1, len(text1)))
                    
                    # Try without whitelist (more flexible)
                    text2 = pytesseract.image_to_string(pil_image, config=psm).strip()
                    if text2 and len(text2) > 0:
                        all_results.append((text2, len(text2)))
                    
                    # Try with OEM (OCR Engine Mode)
                    config_oem = f'{psm} --oem 3'
                    text3 = pytesseract.image_to_string(pil_image, config=config_oem).strip()
                    if text3 and len(text3) > 0:
                        all_results.append((text3, len(text3)))
                        
                except Exception as e:
                    # Don't silently fail - log the error
                    pass
        
        # Get the best result - use quality scoring instead of just length
        if all_results:
            # Score results based on: length, alphanumeric ratio, typical plate format
            scored_results = []
            for text, length in all_results:
                cleaned = ''.join(c if c.isalnum() or c.isspace() or c in '-.' else ' ' for c in text)
                cleaned = ' '.join(cleaned.split()).strip()
                
                if not cleaned or len(cleaned) < 2:
                    continue
                
                # Calculate score
                alnum_count = sum(1 for c in cleaned if c.isalnum())
                alnum_ratio = alnum_count / len(cleaned) if len(cleaned) > 0 else 0
                
                # Prefer results with good alphanumeric ratio (0.7+)
                # Prefer reasonable length (6-15 chars for plates)
                if alnum_ratio >= 0.6:  # At least 60% alphanumeric
                    score = length
                    # Bonus for typical plate length
                    if 6 <= length <= 15:
                        score += 5
                    # Penalty for very long (likely garbage)
                    if length > 20:
                        score *= 0.5
                    scored_results.append((cleaned, score, length))
            
            if scored_results:
                # Sort by score
                scored_results.sort(key=lambda x: x[1], reverse=True)
                # Get top result
                extracted_text = scored_results[0][0]
            else:
                # Fallback: use longest if nothing scored well
                all_results.sort(key=lambda x: x[1], reverse=True)
                if all_results and all_results[0][1] >= 3:  # At least 3 chars
                    cleaned = ''.join(c if c.isalnum() or c.isspace() or c in '-.' else ' ' for c in all_results[0][0])
                    extracted_text = ' '.join(cleaned.split()).strip()
                else:
                    extracted_text = ""
        else:
            extracted_text = ""
        
        processing_time = time.time() - start_time
        
        return extracted_text, processing_time


class GoogleVisionOCREngine:
    """Google Cloud Vision API OCR engine using REST API"""
    
    def __init__(self, api_key: Optional[str] = None, credentials_path: Optional[str] = None):
        """
        Initialize Google Vision OCR client
        
        Args:
            api_key: Google Cloud Vision API key
            credentials_path: Path to Google Cloud credentials JSON file (alternative to API key)
        """
        self.api_key = api_key or GOOGLE_VISION_API_KEY
        self.api_url = "https://vision.googleapis.com/v1/images:annotate"
        self.available = False
        
        if not self.api_key:
            print("Warning: Google Vision API key not provided.")
            print("Set GOOGLE_VISION_API_KEY or pass api_key parameter")
            return
        
        # If credentials_path is provided, try to use it (for service account)
        if credentials_path:
            try:
                import os
                os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = credentials_path
                # Try to use client library if available
                try:
                    from google.cloud import vision
                    self.client = vision.ImageAnnotatorClient()
                    self.use_rest_api = False
                    self.available = True
                    return
                except ImportError:
                    pass
            except Exception as e:
                print(f"Warning: Could not use credentials file: {e}")
        
        # Use REST API with API key
        self.use_rest_api = True
        self.available = True
    
    def preprocess_for_google_vision(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for better Google Vision OCR results
        
        Args:
            image: Input image (numpy array)
            
        Returns:
            Preprocessed image
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Ensure minimum size
        h, w = gray.shape
        if w < 200 or h < 50:
            scale = max(200.0 / w, 50.0 / h)
            new_w, new_h = int(w * scale), int(h * scale)
            gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        # Denoise
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        
        # Enhance contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        
        # Convert back to RGB for Google Vision
        enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
        
        return enhanced_rgb
    
    def extract_text(self, image: np.ndarray) -> Tuple[str, float]:
        """
        Extract text from image using Google Vision OCR
        
        Args:
            image: Input image (numpy array)
            
        Returns:
            Tuple of (extracted_text, processing_time)
        """
        if not self.available:
            return "", 0.0
        
        start_time = time.time()
        
        try:
            # Validate input image
            if image is None or image.size == 0:
                print("[Google Vision] Warning: Empty or invalid image provided")
                return "", time.time() - start_time
            
            # Check image dimensions
            if len(image.shape) == 3:
                h, w = image.shape[:2]
            else:
                h, w = image.shape
            
            if w < 10 or h < 10:
                print(f"[Google Vision] Warning: Image too small: {w}x{h}")
                return "", time.time() - start_time
            
            # Try original image FIRST (best quality, less processing artifacts)
            images_to_try = []
            
            # Add original image first
            if isinstance(image, np.ndarray):
                if len(image.shape) == 3:
                    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                else:
                    image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                images_to_try.append(image_rgb)
            else:
                images_to_try.append(image)
            
            # Then try preprocessed version
            try:
                preprocessed = self.preprocess_for_google_vision(image)
                if preprocessed is not None and preprocessed.size > 0:
                    if isinstance(image, np.ndarray):
                        # Only add if different from original
                        if len(image.shape) == 3:
                            orig_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        else:
                            orig_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                        if not np.array_equal(orig_rgb, preprocessed):
                            images_to_try.append(preprocessed)
                    else:
                        images_to_try.append(preprocessed)
            except Exception as e:
                print(f"[Google Vision] Preprocessing error: {e}")
                # Continue with original image only
            
            best_text = ""
            best_confidence = 0.0
            
            for img_idx, img_to_process in enumerate(images_to_try):
                try:
                    if isinstance(img_to_process, np.ndarray):
                        # Ensure minimum size
                        h_img, w_img = img_to_process.shape[:2]
                        if w_img < 200 or h_img < 50:
                            scale = max(200.0 / w_img, 50.0 / h_img)
                            new_w, new_h = int(w_img * scale), int(h_img * scale)
                            img_to_process = cv2.resize(img_to_process, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                        
                        pil_img = Image.fromarray(img_to_process)
                    else:
                        pil_img = img_to_process
                    
                    # Convert PIL image to base64 - use JPEG for smaller size/faster upload
                    img_byte_arr = io.BytesIO()
                    # Try JPEG first (smaller, faster), fallback to PNG
                    try:
                        pil_img.save(img_byte_arr, format='JPEG', quality=95, optimize=True)
                    except:
                        pil_img.save(img_byte_arr, format='PNG', optimize=True)
                    img_bytes = img_byte_arr.getvalue()
                    
                    # Check size limit (20MB for Google Vision API)
                    if len(img_bytes) > 20 * 1024 * 1024:
                        # Resize if too large
                        new_size = (pil_img.width // 2, pil_img.height // 2)
                        pil_img = pil_img.resize(new_size, Image.Resampling.LANCZOS)
                        img_byte_arr = io.BytesIO()
                        pil_img.save(img_byte_arr, format='JPEG', quality=90, optimize=True)
                        img_bytes = img_byte_arr.getvalue()
                    
                    img_base64 = base64.b64encode(img_bytes).decode('utf-8')
                except Exception as e:
                    print(f"[Google Vision] Image processing error: {e}")
                    continue
                
                if self.use_rest_api:
                    # Use REST API
                    url = f"{self.api_url}?key={self.api_key}"
                    
                    payload = {
                        "requests": [
                            {
                                "image": {
                                    "content": img_base64
                                },
                                "features": [
                                    {
                                        "type": "TEXT_DETECTION",
                                        "maxResults": 10
                                    },
                                    {
                                        "type": "DOCUMENT_TEXT_DETECTION",
                                        "maxResults": 10
                                    }
                                ],
                                "imageContext": {
                                    "languageHints": ["en"]
                                }
                            }
                        ]
                    }
                    
                    headers = {
                        "Content-Type": "application/json"
                    }
                    
                    try:
                        response = requests.post(url, json=payload, headers=headers, timeout=30)
                        
                        # Check response status
                        if response.status_code != 200:
                            print(f"[Google Vision] HTTP {response.status_code}: {response.text[:200]}")
                            if response.status_code == 403:
                                print(f"[Google Vision] API key issue. Key used: {self.api_key[:20]}...")
                            continue
                        
                        response.raise_for_status()
                        result = response.json()
                        
                        # Debug: print response structure (first time only)
                        if img_idx == 0 and not best_text:
                            print(f"[Google Vision] API response received. Status: {response.status_code}")
                        
                        # Extract text from response
                        text_candidates = []
                        if 'responses' in result and len(result['responses']) > 0:
                            response_data = result['responses'][0]
                            
                            # Check for errors first
                            if 'error' in response_data:
                                error_msg = response_data['error'].get('message', 'Unknown error')
                                error_code = response_data['error'].get('code', '')
                                print(f"[Google Vision] API error: {error_msg} (code: {error_code})")
                                # Continue to next image if error
                                continue
                            
                            # Try fullTextAnnotation first (more accurate for structured text)
                            if 'fullTextAnnotation' in response_data:
                                full_text = response_data['fullTextAnnotation'].get('text', '').strip()
                                if full_text:
                                    text_candidates.append((full_text, 0.9))  # High confidence
                                    if img_idx == 0:
                                        print(f"[Google Vision] Found fullTextAnnotation: {full_text[:50]}...")
                            
                            # Try TEXT_DETECTION
                            if 'textAnnotations' in response_data and len(response_data['textAnnotations']) > 0:
                                # First annotation is all text combined
                                all_text = response_data['textAnnotations'][0].get('description', '').strip()
                                if all_text:
                                    text_candidates.append((all_text, 0.8))
                                    if img_idx == 0 and not text_candidates:
                                        print(f"[Google Vision] Found textAnnotations[0]: {all_text[:50]}...")
                                
                                # Also try individual detections for better accuracy
                                for idx, annotation in enumerate(response_data['textAnnotations'][1:6]):  # Limit to first 5
                                    desc = annotation.get('description', '').strip()
                                    if desc and len(desc) >= 1:  # Lower threshold
                                        text_candidates.append((desc, 0.7))
                            
                            # Debug: show what we found
                            if img_idx == 0 and not text_candidates:
                                print(f"[Google Vision] No text found in response. Available keys: {list(response_data.keys())}")
                        else:
                            if img_idx == 0:
                                print(f"[Google Vision] No responses in result. Keys: {list(result.keys())}")
                        
                        # Use best text result (prioritize by confidence, then length)
                        if text_candidates:
                            # Sort by confidence, then length
                            text_candidates.sort(key=lambda x: (x[1], len(x[0])), reverse=True)
                            candidate, confidence = text_candidates[0]
                            
                            # Clean candidate - be more lenient
                            cleaned = ''.join(c if c.isalnum() or c.isspace() or c in '-.' else ' ' for c in candidate)
                            cleaned = ' '.join(cleaned.split()).strip()
                            
                            # More lenient validation - accept any text with at least 1 alphanumeric
                            if cleaned and len(cleaned) >= 1:
                                # Check if it has any alphanumeric OR if it's short (might be partial)
                                if any(c.isalnum() for c in cleaned) or len(cleaned) <= 10:
                                    # Use if better confidence or longer and valid
                                    if confidence > best_confidence or (len(cleaned) > len(best_text) and confidence >= 0.5):
                                        best_text = cleaned
                                        best_confidence = confidence
                                        if img_idx == 0:
                                            print(f"[Google Vision] Selected text: {best_text}")
                        else:
                            if img_idx == 0:
                                print(f"[Google Vision] No text candidates found from this image")
                                
                    except requests.exceptions.Timeout:
                        print(f"[Google Vision] Request timeout (image {img_idx+1})")
                        continue
                    except requests.exceptions.HTTPError as e:
                        print(f"[Google Vision] HTTP error: {e}")
                        if e.response.status_code == 400:
                            # Bad request - might be image issue, try next
                            continue
                        elif e.response.status_code == 403:
                            print("[Google Vision] API key may be invalid or quota exceeded")
                            break  # Don't retry if auth issue
                        continue
                    except requests.exceptions.RequestException as e:
                        print(f"[Google Vision] Request error: {e}")
                        continue
                    except Exception as e:
                        print(f"[Google Vision] Processing error: {e}")
                        continue
                else:
                    # Use client library (if credentials_path was used)
                    from google.cloud import vision
                    img_byte_arr_client = io.BytesIO()
                    pil_img.save(img_byte_arr_client, format='PNG')
                    img_byte_arr_client = img_byte_arr_client.getvalue()
                    
                    vision_image = vision.Image(content=img_byte_arr_client)
                    response = self.client.text_detection(image=vision_image)
                    texts = response.text_annotations
                    
                    if texts:
                        text_candidate = texts[0].description.strip()
                        if len(text_candidate) > len(best_text):
                            best_text = text_candidate
                    
                    if response.error.message:
                        if not best_text:
                            continue
            
            # Clean and return best text
            if best_text:
                # Clean the text - remove unwanted characters
                cleaned = ' '.join(best_text.split())  # Normalize whitespace
                # Remove special characters but keep alphanumeric and spaces
                cleaned = ''.join(c if c.isalnum() or c.isspace() or c in '-.' else ' ' for c in cleaned)
                cleaned = ' '.join(cleaned.split())
                extracted_text = cleaned.strip()
                
                # Final validation - must have at least some alphanumeric
                if not any(c.isalnum() for c in extracted_text):
                    extracted_text = ""
            else:
                extracted_text = ""
                # Debug: save image if no results
                try:
                    debug_path = "outputs/google_vision_debug.png"
                    os.makedirs("outputs", exist_ok=True)
                    if len(image.shape) == 3:
                        cv2.imwrite(debug_path, image)
                    else:
                        cv2.imwrite(debug_path, cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
                except:
                    pass
            
            processing_time = time.time() - start_time
            return extracted_text, processing_time
            
        except requests.exceptions.RequestException as e:
            print(f"Google Vision API request error: {e}")
            return "", time.time() - start_time
        except Exception as e:
            print(f"Google Vision OCR error: {e}")
            return "", time.time() - start_time


class OCREngineManager:
    """Manager class to run all OCR engines and compare results"""
    
    def __init__(self, google_api_key: Optional[str] = None, google_credentials_path: Optional[str] = None):
        """
        Initialize all OCR engines
        
        Args:
            google_api_key: Google Cloud Vision API key
            google_credentials_path: Path to Google Cloud credentials JSON file (alternative to API key)
        """
        self.easyocr_engine = EasyOCREngine()
        self.tesseract_engine = TesseractOCREngine()
        self.google_vision_engine = GoogleVisionOCREngine(api_key=google_api_key, credentials_path=google_credentials_path)
    
    def run_all_ocr(self, image: np.ndarray) -> Dict[str, Dict[str, any]]:
        """
        Run all OCR engines on the same image
        
        Args:
            image: Input plate image (numpy array)
            
        Returns:
            Dictionary with results from each OCR engine
        """
        results = {}
        
        # Run EasyOCR
        easyocr_text, easyocr_time = self.easyocr_engine.extract_text(image)
        results['EasyOCR'] = {
            'text': easyocr_text,
            'time': easyocr_time
        }
        
        # Run Tesseract OCR
        tesseract_text, tesseract_time = self.tesseract_engine.extract_text(image)
        results['Tesseract'] = {
            'text': tesseract_text,
            'time': tesseract_time
        }
        
        # Run Google Vision OCR
        google_text, google_time = self.google_vision_engine.extract_text(image)
        results['Google Vision'] = {
            'text': google_text,
            'time': google_time
        }
        
        return results

