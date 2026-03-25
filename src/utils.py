"""
Utility functions for the parking detection system
"""

import pickle
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple
import json


def load_parking_coordinates(filepath: str) -> List[Tuple[int, int, int, int]]:
    """
    Load parking space coordinates from file
    
    Args:
        filepath: Path to coordinates file (.pkl or .json)
        
    Returns:
        List of (x, y, w, h) tuples
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        print(f"Warning: Coordinates file not found: {filepath}")
        print("Generating default coordinates...")
        return generate_default_coordinates()
    
    if filepath.suffix == '.pkl':
        with open(filepath, 'rb') as f:
            coordinates = pickle.load(f)
    elif filepath.suffix == '.json':
        with open(filepath, 'r') as f:
            data = json.load(f)
            coordinates = [tuple(coord) for coord in data['coordinates']]
    else:
        raise ValueError(f"Unsupported file format: {filepath.suffix}")
    
    return coordinates


def save_parking_coordinates(coordinates: List[Tuple], filepath: str):
    """
    Save parking space coordinates to file
    
    Args:
        coordinates: List of (x, y, w, h) tuples
        filepath: Path to save coordinates
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    if filepath.suffix == '.pkl':
        with open(filepath, 'wb') as f:
            pickle.dump(coordinates, f)
    elif filepath.suffix == '.json':
        data = {'coordinates': [list(coord) for coord in coordinates]}
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    print(f"Coordinates saved to: {filepath}")


def generate_default_coordinates() -> List[Tuple[int, int, int, int]]:
    """
    Generate default parking space coordinates for demo
    
    Returns:
        List of (x, y, w, h) tuples
    """
    # Create a grid of parking spaces (3x4 = 12 spaces)
    coordinates = []
    space_width = 100
    space_height = 150
    spacing_x = 20
    spacing_y = 20
    start_x = 50
    start_y = 50
    
    for row in range(3):
        for col in range(4):
            x = start_x + col * (space_width + spacing_x)
            y = start_y + row * (space_height + spacing_y)
            coordinates.append((x, y, space_width, space_height))
    
    return coordinates


def create_sample_parking_image(width=800, height=600, 
                                num_occupied=5) -> np.ndarray:
    """
    Create a sample parking lot image for testing
    
    Args:
        width: Image width
        height: Image height
        num_occupied: Number of occupied spaces
        
    Returns:
        Sample parking lot image
    """
    # Create background (asphalt)
    image = np.ones((height, width, 3), dtype=np.uint8) * 50
    
    # Get parking coordinates
    coordinates = generate_default_coordinates()
    
    # Randomly select occupied spaces
    occupied_indices = np.random.choice(
        len(coordinates), 
        size=num_occupied, 
        replace=False
    )
    
    for i, (x, y, w, h) in enumerate(coordinates):
        if i in occupied_indices:
            # Draw occupied space (with a car)
            car_color = (
                np.random.randint(0, 256),
                np.random.randint(0, 256),
                np.random.randint(0, 256)
            )
            cv2.rectangle(image, (x+10, y+20), (x+w-10, y+h-20), car_color, -1)
        else:
            # Draw empty space (brighter)
            cv2.rectangle(image, (x, y), (x+w, y+h), (180, 180, 180), -1)
        
        # Draw parking lines
        cv2.rectangle(image, (x, y), (x+w, y+h), (255, 255, 255), 2)
    
    return image


def draw_statistics(image: np.ndarray, stats: dict) -> np.ndarray:
    """
    Draw statistics overlay on image
    
    Args:
        image: Input image
        stats: Statistics dictionary
        
    Returns:
        Image with statistics overlay
    """
    result = image.copy()
    height, width = result.shape[:2]
    
    # Create semi-transparent overlay
    overlay = result.copy()
    cv2.rectangle(overlay, (10, height-100), (300, height-10), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, result, 0.3, 0, result)
    
    # Add text
    font = cv2.FONT_HERSHEY_SIMPLEX
    y_offset = height - 75
    
    cv2.putText(result, f"Total Spaces: {stats['total']}", 
                (20, y_offset), font, 0.6, (255, 255, 255), 2)
    y_offset += 25
    
    cv2.putText(result, f"Available: {stats['available']} ({stats['available_percent']:.1f}%)", 
                (20, y_offset), font, 0.6, (0, 255, 0), 2)
    y_offset += 25
    
    cv2.putText(result, f"Occupied: {stats['occupied']} ({stats['occupied_percent']:.1f}%)", 
                (20, y_offset), font, 0.6, (0, 0, 255), 2)
    
    return result


def setup_demo_data(data_dir='data'):
    """
    Set up demo data for the project
    
    Args:
        data_dir: Directory to save demo data
    """
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    
    # Generate sample image
    print("Generating sample parking lot image...")
    sample_image = create_sample_parking_image()
    cv2.imwrite(str(data_path / 'sample_parking.jpg'), sample_image)
    
    # Generate and save coordinates
    print("Generating parking coordinates...")
    coordinates = generate_default_coordinates()
    save_parking_coordinates(coordinates, str(data_path / 'parking_coordinates.pkl'))
    save_parking_coordinates(coordinates, str(data_path / 'parking_coordinates.json'))
    
    print(f"Demo data created in {data_dir}/")


if __name__ == "__main__":
    # Run this to set up demo data
    setup_demo_data()
