"""Biomechanical analysis utilities"""
import numpy as np
from typing import Tuple, Optional
import math


def calculate_angle(
    point1: Tuple[float, float],
    point2: Tuple[float, float],
    point3: Tuple[float, float]
) -> float:
    """
    Calculate angle between three points (point2 is the vertex)
    
    Args:
        point1: First point (x, y)
        point2: Vertex point (x, y)
        point3: Third point (x, y)
        
    Returns:
        Angle in degrees
    """
    x1, y1 = point1
    x2, y2 = point2
    x3, y3 = point3
    
    # Calculate vectors
    vector1 = (x1 - x2, y1 - y2)
    vector2 = (x3 - x2, y3 - y2)
    
    # Calculate dot product and magnitudes
    dot_product = vector1[0] * vector2[0] + vector1[1] * vector2[1]
    magnitude1 = math.sqrt(vector1[0]**2 + vector1[1]**2)
    magnitude2 = math.sqrt(vector2[0]**2 + vector2[1]**2)
    
    # Avoid division by zero
    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0
    
    # Calculate angle
    cos_angle = dot_product / (magnitude1 * magnitude2)
    cos_angle = max(-1.0, min(1.0, cos_angle))  # Clamp to [-1, 1]
    angle_rad = math.acos(cos_angle)
    angle_deg = math.degrees(angle_rad)
    
    return angle_deg


def calculate_rotation_angle(
    left_point: Tuple[float, float],
    right_point: Tuple[float, float],
    reference_horizontal: bool = True
) -> float:
    """
    Calculate rotation angle of a line segment
    
    Args:
        left_point: Left endpoint (x, y)
        right_point: Right endpoint (x, y)
        reference_horizontal: If True, measure from horizontal; else from vertical
        
    Returns:
        Rotation angle in degrees
    """
    x1, y1 = left_point
    x2, y2 = right_point
    
    # Calculate angle from horizontal
    dx = x2 - x1
    dy = y2 - y1
    
    if dx == 0:
        return 90.0 if dy > 0 else -90.0
    
    angle_rad = math.atan2(dy, dx)
    angle_deg = math.degrees(angle_rad)
    
    if not reference_horizontal:
        angle_deg = 90.0 - angle_deg
    
    return angle_deg


def calculate_distance(
    point1: Tuple[float, float],
    point2: Tuple[float, float]
) -> float:
    """
    Calculate Euclidean distance between two points
    
    Args:
        point1: First point (x, y)
        point2: Second point (x, y)
        
    Returns:
        Distance
    """
    x1, y1 = point1
    x2, y2 = point2
    
    return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)


def calculate_velocity(
    pos1: Tuple[float, float],
    pos2: Tuple[float, float],
    time_diff_ms: float
) -> float:
    """
    Calculate velocity between two positions
    
    Args:
        pos1: Position at time 1
        pos2: Position at time 2
        time_diff_ms: Time difference in milliseconds
        
    Returns:
        Velocity (units per second)
    """
    if time_diff_ms == 0:
        return 0.0
    
    distance = calculate_distance(pos1, pos2)
    velocity = (distance / time_diff_ms) * 1000  # Convert to per second
    
    return velocity


def normalize_coordinates(
    point: Tuple[float, float],
    image_width: int,
    image_height: int
) -> Tuple[float, float]:
    """
    Convert normalized coordinates (0-1) to pixel coordinates
    
    Args:
        point: Normalized point (x, y)
        image_width: Image width in pixels
        image_height: Image height in pixels
        
    Returns:
        Pixel coordinates (x, y)
    """
    x, y = point
    pixel_x = x * image_width
    pixel_y = y * image_height
    
    return (pixel_x, pixel_y)


def calculate_center_of_mass(
    points: list,
    weights: Optional[list] = None
) -> Tuple[float, float]:
    """
    Calculate weighted center of mass for a set of points
    
    Args:
        points: List of (x, y) points
        weights: Optional weights for each point
        
    Returns:
        Center of mass (x, y)
    """
    if not points:
        return (0.0, 0.0)
    
    if weights is None:
        weights = [1.0] * len(points)
    
    total_weight = sum(weights)
    if total_weight == 0:
        return (0.0, 0.0)
    
    weighted_x = sum(p[0] * w for p, w in zip(points, weights))
    weighted_y = sum(p[1] * w for p, w in zip(points, weights))
    
    com_x = weighted_x / total_weight
    com_y = weighted_y / total_weight
    
    return (com_x, com_y)


def smooth_angle_sequence(
    angles: list,
    window_size: int = 5
) -> list:
    """
    Smooth angle sequence using moving average
    
    Args:
        angles: List of angles
        window_size: Window size for smoothing
        
    Returns:
        Smoothed angles
    """
    if len(angles) < window_size:
        return angles
    
    smoothed = []
    half_window = window_size // 2
    
    for i in range(len(angles)):
        start = max(0, i - half_window)
        end = min(len(angles), i + half_window + 1)
        
        window = angles[start:end]
        avg = sum(window) / len(window)
        smoothed.append(avg)
    
    return smoothed
