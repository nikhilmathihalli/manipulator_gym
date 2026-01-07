# cv_coordinate_detector.py
"""
CV-based coordinate detection for objects in images.
Automatically finds pixel coordinates for objects mentioned in commands.
"""
import cv2
import numpy as np
import re
from typing import Dict, Optional, Tuple, List
from PIL import Image


class CVCoordinateDetector:
    """Detects object coordinates in images using computer vision."""
    
    def __init__(self, method: str = "template_matching"):
        """
        Initialize coordinate detector.
        
        Args:
            method: Detection method ("template_matching", "color_segmentation", "yolo")
        """
        self.method = method
        # TODO: Add support for YOLO or other advanced methods if needed
    
    def detect_object_coordinates(self, image_np: np.ndarray, 
                                 object_name: str) -> Optional[Tuple[int, int]]:
        """
        Detect pixel coordinates for an object in the image.
        
        Args:
            image_np: Image as numpy array (RGB or BGR)
            object_name: Name/description of object (e.g., "tomato", "red pepper", "blue plate")
        
        Returns:
            Tuple (x, y) of pixel coordinates, or None if not found
        """
        if self.method == "color_segmentation":
            return self._detect_by_color_segmentation(image_np, object_name)
        elif self.method == "template_matching":
            return self._detect_by_template_matching(image_np, object_name)
        else:
            # Fallback: center of image (not ideal, but better than nothing)
            h, w = image_np.shape[:2]
            return (w // 2, h // 2)
    
    def _detect_by_color_segmentation(self, image_np: np.ndarray, 
                                      object_name: str) -> Optional[Tuple[int, int]]:
        """
        Detect object by color segmentation based on object name.
        This is a simple heuristic-based approach.
        """
        # Convert to HSV for better color segmentation
        if len(image_np.shape) == 3:
            if image_np.shape[2] == 3:
                # Assume RGB, convert to BGR for OpenCV
                hsv = cv2.cvtColor(image_np, cv2.COLOR_RGB2HSV)
            else:
                hsv = cv2.cvtColor(image_np, cv2.COLOR_BGRA2HSV)
        else:
            return None
        
        # Simple color-based detection based on object name
        object_name_lower = object_name.lower()
        
        # Define color ranges for common objects (HSV)
        color_ranges = {
            "red": ([0, 50, 50], [10, 255, 255]),
            "green": ([40, 50, 50], [80, 255, 255]),
            "blue": ([100, 50, 50], [130, 255, 255]),
            "yellow": ([20, 50, 50], [30, 255, 255]),
            "orange": ([10, 50, 50], [20, 255, 255]),
        }
        
        # Determine which color to look for
        target_color = None
        for color, (lower, upper) in color_ranges.items():
            if color in object_name_lower:
                target_color = (np.array(lower), np.array(upper))
                break
        
        if target_color is None:
            # Default: look for any prominent colored object
            # Use a broad range that captures most colors
            lower = np.array([0, 30, 30])
            upper = np.array([180, 255, 255])
        else:
            lower, upper = target_color
        
        # Create mask
        mask = cv2.inRange(hsv, lower, upper)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return None
        
        # Find largest contour (likely the object)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Get centroid
        M = cv2.moments(largest_contour)
        if M["m00"] == 0:
            return None
        
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        
        return (cx, cy)
    
    def _detect_by_template_matching(self, image_np: np.ndarray, 
                                   object_name: str) -> Optional[Tuple[int, int]]:
        """
        Placeholder for template matching.
        For now, uses color segmentation as fallback.
        """
        return self._detect_by_color_segmentation(image_np, object_name)
    
    def resolve_placeholders(self, image_np: np.ndarray, 
                            command_with_placeholders: str) -> Tuple[str, Dict[str, np.ndarray]]:
        """
        Resolve placeholders in command by finding object coordinates.
        
        Args:
            image_np: Current image as numpy array
            command_with_placeholders: Command string with placeholders like "<tomato>", "<blue plate>"
        
        Returns:
            Tuple of (resolved_command, pixel_dict)
            - resolved_command: Command with placeholders replaced by coordinates
            - pixel_dict: Dictionary mapping placeholder names to [x, y] arrays
        """
        # Find all placeholders
        pattern = r"<([^>]+)>"
        matches = re.findall(pattern, command_with_placeholders)
        
        if len(matches) == 0:
            return command_with_placeholders, {}
        
        pixel_dict = {}
        resolved_command = command_with_placeholders
        
        for placeholder_name in matches:
            # Clean up placeholder name (remove extra spaces, etc.)
            object_name = placeholder_name.strip()
            
            # Detect coordinates
            coords = self.detect_object_coordinates(image_np, object_name)
            
            if coords is not None:
                x, y = coords
                pixel_dict[placeholder_name] = np.array([x, y])
                # Replace placeholder with coordinates in command
                resolved_command = resolved_command.replace(
                    f"<{placeholder_name}>", 
                    f"[{x}, {y}]"
                )
            else:
                # If detection failed, use center of image as fallback
                h, w = image_np.shape[:2]
                x, y = w // 2, h // 2
                pixel_dict[placeholder_name] = np.array([x, y])
                resolved_command = resolved_command.replace(
                    f"<{placeholder_name}>", 
                    f"[{x}, {y}]"
                )
                print(f"Warning: Could not detect '{object_name}', using center coordinates ({x}, {y})")
        
        return resolved_command, pixel_dict

