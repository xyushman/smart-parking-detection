"""
Unit tests for parking detector
"""

import pytest
import numpy as np
import cv2
from src.detector import ParkingDetector
from src.utils import generate_default_coordinates, create_sample_parking_image


class TestParkingDetector:
    """Test cases for ParkingDetector class"""
    
    @pytest.fixture
    def detector(self):
        """Create detector instance for testing"""
        # Note: In a real environment, we'd need to mock the model or provide a dummy model_path
        # For 'traditional' mode, no model is needed.
        return ParkingDetector(mode='traditional')
    
    @pytest.fixture
    def sample_image(self):
        """Create sample parking lot image"""
        return create_sample_parking_image()
    
    @pytest.fixture
    def parking_spaces(self):
        """Get parking space coordinates"""
        return generate_default_coordinates()
    
    def test_detector_initialization(self, detector):
        """Test detector initialization"""
        assert detector is not None
        assert detector.mode == 'traditional'
        assert detector.threshold == 0.6
    
    def test_detect_returns_image_and_stats(self, detector, sample_image, parking_spaces):
        """Test that detect returns proper types"""
        result_image, stats = detector.detect(sample_image, parking_spaces)
        
        assert isinstance(result_image, np.ndarray)
        assert isinstance(stats, dict)
        assert 'total' in stats
        assert 'available' in stats
        assert 'occupied' in stats
    
    def test_statistics_sum(self, detector, sample_image, parking_spaces):
        """Test that available + occupied = total"""
        _, stats = detector.detect(sample_image, parking_spaces)
        
        assert stats['available'] + stats['occupied'] == stats['total']
    
    def test_percentage_calculation(self, detector, sample_image, parking_spaces):
        """Test percentage calculations"""
        _, stats = detector.detect(sample_image, parking_spaces)
        
        expected_available_percent = (stats['available'] / stats['total']) * 100
        expected_occupied_percent = (stats['occupied'] / stats['total']) * 100
        
        assert abs(stats['available_percent'] - expected_available_percent) < 0.1
        assert abs(stats['occupied_percent'] - expected_occupied_percent) < 0.1
    
    def test_different_modes(self, sample_image, parking_spaces):
        """Test different detection modes"""
        modes = ['traditional', 'hybrid']
        
        for mode in modes:
            detector = ParkingDetector(mode=mode)
            result_image, stats = detector.detect(sample_image, parking_spaces)
            
            assert result_image is not None
            assert stats['total'] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
