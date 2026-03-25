"""
Parking Space Detector
Main detection logic using both traditional CV and deep learning
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict
import tensorflow as tf
from pathlib import Path


class ParkingDetector:
    """Parking space detection using computer vision"""
    
    def __init__(self, mode='hybrid', threshold=0.6, model_path=None):
        """
        Initialize the detector
        
        Args:
            mode: 'traditional', 'dl', or 'hybrid'
            threshold: Confidence threshold for classification
            model_path: Path to trained model (if using DL)
        """
        self.mode = mode
        self.threshold = threshold
        self.model = None
        
        if mode in ['dl', 'hybrid']:
            self.model = self._load_model(model_path)
    
    def _load_model(self, model_path):
        """Load the deep learning model"""
        if model_path and Path(model_path).exists():
            return tf.keras.models.load_model(model_path)
        else:
            # Return a simple CNN model for demonstration
            return self._create_simple_model()
    
    def _create_simple_model(self):
        """Create a simple CNN model for demonstration"""
        model = tf.keras.Sequential([
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 3)),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        return model
    
    def detect(self, image: np.ndarray, parking_spaces: List[Tuple]) -> Tuple[np.ndarray, Dict]:
        """
        Detect parking space occupancy
        
        Args:
            image: Input image
            parking_spaces: List of (x, y, w, h) tuples for each parking space
            
        Returns:
            Annotated image and statistics dictionary
        """
        result_image = image.copy()
        available_count = 0
        occupied_count = 0
        
        for i, (x, y, w, h) in enumerate(parking_spaces):
            # Extract parking space region
            space_img = image[y:y+h, x:x+w]
            
            # Determine if space is available
            if self.mode == 'traditional':
                is_available = self._detect_traditional(space_img)
            elif self.mode == 'dl':
                is_available = self._detect_dl(space_img)
            else:  # hybrid
                is_available = self._detect_hybrid(space_img)
            
            # Update counts
            if is_available:
                available_count += 1
                color = (0, 255, 0)  # Green
                label = "Available"
            else:
                occupied_count += 1
                color = (0, 0, 255)  # Red
                label = "Occupied"
            
            # Draw bounding box
            cv2.rectangle(result_image, (x, y), (x+w, y+h), color, 2)
            
            # Add label
            label_y = y - 10 if y > 20 else y + h + 20
            cv2.putText(
                result_image,
                f"{i+1}: {label}",
                (x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )
        
        # Prepare statistics
        total = len(parking_spaces)
        stats = {
            'total': total,
            'available': available_count,
            'occupied': occupied_count,
            'available_percent': (available_count / total * 100) if total > 0 else 0,
            'occupied_percent': (occupied_count / total * 100) if total > 0 else 0
        }
        
        return result_image, stats
    
    def _detect_traditional(self, space_img: np.ndarray) -> bool:
        """
        Traditional computer vision approach
        Uses pixel intensity analysis
        """
        # Convert to grayscale
        if len(space_img.shape) == 3:
            gray = cv2.cvtColor(space_img, cv2.COLOR_BGR2GRAY)
        else:
            gray = space_img
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Calculate mean intensity
        mean_intensity = np.mean(blurred)
        
        # Calculate edge density
        edges = cv2.Canny(blurred, 50, 150)
        edge_density = np.sum(edges) / (edges.size * 255)  # Canny edges are 255
        
        # Simple heuristic: empty spaces are usually brighter and have fewer edges
        is_available = mean_intensity > 100 and edge_density < 0.2
        
        return is_available
    
    def _detect_dl(self, space_img: np.ndarray) -> bool:
        """
        Deep learning approach
        Uses CNN for classification
        """
        if self.model is None:
            return self._detect_traditional(space_img)
        
        # Preprocess image
        img_resized = cv2.resize(space_img, (48, 48))
        img_normalized = img_resized / 255.0
        img_batch = np.expand_dims(img_normalized, axis=0)
        
        # Predict
        prediction = self.model.predict(img_batch, verbose=0)[0][0]
        
        # Threshold
        is_available = prediction > self.threshold
        
        return is_available
    
    def _detect_hybrid(self, space_img: np.ndarray) -> bool:
        """
        Hybrid approach combining traditional and DL
        """
        traditional_result = self._detect_traditional(space_img)
        
        if self.model is not None:
            dl_result = self._detect_dl(space_img)
            # Use voting: both methods must agree
            return traditional_result and dl_result
        else:
            return traditional_result
