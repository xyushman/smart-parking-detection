"""
Smart Parking Space Detection System
Main entry point for the application
"""

import argparse
import cv2
import numpy as np
from pathlib import Path
import sys

from src.detector import ParkingDetector
from src.utils import load_parking_coordinates, save_parking_coordinates

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Smart Parking Space Detection System'
    )
    
    parser.add_argument(
        '--image', 
        type=str, 
        help='Path to input image'
    )
    
    parser.add_argument(
        '--video', 
        type=str, 
        help='Path to input video'
    )
    
    parser.add_argument(
        '--source', 
        type=int, 
        help='Camera source (0 for webcam)'
    )
    
    parser.add_argument(
        '--output', 
        type=str, 
        default='results/output.jpg',
        help='Path to save output'
    )
    
    parser.add_argument(
        '--coords', 
        type=str, 
        default='data/parking_coordinates.pkl',
        help='Path to parking coordinates file'
    )
    
    parser.add_argument(
        '--threshold', 
        type=float, 
        default=0.6,
        help='Detection confidence threshold'
    )
    
    parser.add_argument(
        '--mode', 
        type=str, 
        choices=['traditional', 'dl', 'hybrid'],
        default='hybrid',
        help='Detection mode: traditional CV, deep learning, or hybrid'
    )
    
    return parser.parse_args()


def process_image(detector, image_path, output_path, coords_path):
    """Process a single image"""
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image from {image_path}")
        return
    
    # Load parking coordinates
    parking_spaces = load_parking_coordinates(coords_path)
    
    # Detect parking spaces
    result_image, stats = detector.detect(image, parking_spaces)
    
    # Display statistics
    print(f"\n{'='*50}")
    print(f"Parking Space Detection Results")
    print(f"{'='*50}")
    print(f"Total Spaces: {stats['total']}")
    print(f"Available: {stats['available']} ({stats['available_percent']:.1f}%)")
    print(f"Occupied: {stats['occupied']} ({stats['occupied_percent']:.1f}%)")
    print(f"{'='*50}\n")
    
    # Save result
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, result_image)
    print(f"Result saved to: {output_path}")
    
    # Display result
    cv2.imshow('Parking Detection', result_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def process_video(detector, video_path, coords_path):
    """Process a video file or camera stream"""
    # Open video source
    if isinstance(video_path, int):
        cap = cv2.VideoCapture(video_path)
        source_name = f"Camera {video_path}"
    else:
        cap = cv2.VideoCapture(video_path)
        source_name = video_path
    
    if not cap.isOpened():
        print(f"Error: Could not open video source {source_name}")
        return
    
    # Load parking coordinates
    parking_spaces = load_parking_coordinates(coords_path)
    
    print(f"Processing video from: {source_name}")
    print("Press 'q' to quit, 's' to save current frame")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Detect parking spaces
        result_frame, stats = detector.detect(frame, parking_spaces)
        
        # Add statistics to frame
        info_text = f"Available: {stats['available']}/{stats['total']} | Frame: {frame_count}"
        cv2.putText(
            result_frame, 
            info_text, 
            (10, 30), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.7, 
            (255, 255, 255), 
            2
        )
        
        # Display
        cv2.imshow('Parking Detection - Press Q to quit', result_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            save_path = f"results/frame_{frame_count}.jpg"
            cv2.imwrite(save_path, result_frame)
            print(f"Frame saved to: {save_path}")
    
    cap.release()
    cv2.destroyAllWindows()
    print(f"\nProcessed {frame_count} frames")


def main():
    """Main function"""
    args = parse_arguments()
    
    # Initialize detector
    print("Initializing Parking Detector...")
    detector = ParkingDetector(
        mode=args.mode,
        threshold=args.threshold
    )
    
    # Process based on input type
    if args.image:
        process_image(
            detector, 
            args.image, 
            args.output, 
            args.coords
        )
    elif args.video:
        process_video(
            detector, 
            args.video, 
            args.coords
        )
    elif args.source is not None:
        process_video(
            detector, 
            args.source, 
            args.coords
        )
    else:
        print("Error: Please specify --image, --video, or --source")
        sys.exit(1)


if __name__ == "__main__":
    main()
