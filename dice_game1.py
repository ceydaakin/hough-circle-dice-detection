"""
BLG453E Computer Vision Homework 3 - Part 2: Dice Game 1 (Static Dice)
======================================================================

This script plays Dice Game 1 (static/non-rotating dice) using:
- Edge detection to locate dice
- Hough Circle Detection to count dots
- Connected Components Analysis as a fallback

Controls: Press A, S, or D to select left, middle, or right die.

Usage: python dice_game1.py
"""

import pyautogui
import cv2
import numpy as np
import time

# Disable pyautogui fail-safe
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05

SCREEN_REGION = None  # Set to (left, top, width, height) to capture specific region
DEBUG_MODE = False  # Set to True to save debug images


def take_screenshot(region=None):
    """Take a screenshot of the game screen."""
    screenshot = pyautogui.screenshot(region=region)
    frame = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
    return frame


def press_key(key):
    """Simulate a key press."""
    pyautogui.press(key)


def detect_dice_regions(frame):
    """
    Detect dice regions in the frame using edge detection.

    Returns list of bounding boxes (x, y, w, h) sorted left to right.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Edge detection
    edges = cv2.Canny(blurred, 30, 100)

    # Dilate edges to connect nearby components
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=2)

    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    dice_boxes = []
    img_height, img_width = frame.shape[:2]

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / float(h) if h > 0 else 0
        area = w * h

        # Filter for square-like shapes with reasonable size
        # Dice should be roughly square and have significant area
        min_area = (img_width * img_height) * 0.005  # At least 0.5% of image
        max_area = (img_width * img_height) * 0.15   # At most 15% of image

        if 0.6 < aspect < 1.6 and min_area < area < max_area:
            dice_boxes.append((x, y, w, h))

    # Sort left to right
    dice_boxes = sorted(dice_boxes, key=lambda b: b[0])

    # If we don't detect exactly 3 dice, use fallback regions
    if len(dice_boxes) != 3:
        h, w = frame.shape[:2]
        step = w // 3
        # Assume dice are in the middle third of height
        dice_boxes = [
            (i * step + step // 6, h // 4, step * 2 // 3, h // 2)
            for i in range(3)
        ]

    return dice_boxes


def hough_circle_detection(roi_gray, roi_size):
    """
    Implement Hough Circle Detection to count dots on a die.

    Parameters:
    -----------
    roi_gray : ndarray
        Grayscale image of the die region
    roi_size : tuple
        (width, height) of the ROI

    Returns:
    --------
    count : int
        Number of dots detected
    circles : ndarray or None
        Detected circles
    """
    w, h = roi_size

    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(roi_gray, (9, 9), 2)

    # Hough Circle Detection parameters
    # dp: Inverse ratio of resolution (1 = same as input)
    # minDist: Minimum distance between circle centers
    # param1: Higher threshold for Canny edge detection
    # param2: Accumulator threshold (lower = more circles)
    # minRadius/maxRadius: Expected dot sizes relative to die size

    min_radius = max(3, w // 20)
    max_radius = max(10, w // 6)
    min_dist = max(min_radius * 2, w // 8)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_dist,
        param1=50,
        param2=18,
        minRadius=min_radius,
        maxRadius=max_radius
    )

    if circles is not None:
        # Filter circles by intensity (dots should be darker)
        valid_circles = []
        for circle in circles[0]:
            cx, cy, r = int(circle[0]), int(circle[1]), int(circle[2])

            # Check if circle center is within bounds
            if 0 <= cx < w and 0 <= cy < h:
                # Check intensity at center (dots are dark)
                intensity = blurred[cy, cx]
                if intensity < 150:  # Dark region
                    valid_circles.append(circle)

        return len(valid_circles), np.array([valid_circles]) if valid_circles else None

    return 0, None


def connected_components_analysis(roi_gray):
    """
    Use connected components analysis to count dots as a fallback.

    Parameters:
    -----------
    roi_gray : ndarray
        Grayscale image of the die region

    Returns:
    --------
    count : int
        Number of dots detected
    """
    # Adaptive thresholding works better for varying lighting
    thresh = cv2.adaptiveThreshold(
        roi_gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11, 2
    )

    # Morphological operations to clean up
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # Connected components analysis
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh)

    # Filter components by size and shape (dots are small and round)
    roi_area = roi_gray.shape[0] * roi_gray.shape[1]
    min_dot_area = roi_area * 0.005  # Minimum 0.5% of ROI
    max_dot_area = roi_area * 0.08   # Maximum 8% of ROI

    dot_count = 0
    for i in range(1, num_labels):  # Skip background (label 0)
        area = stats[i, cv2.CC_STAT_AREA]
        width = stats[i, cv2.CC_STAT_WIDTH]
        height = stats[i, cv2.CC_STAT_HEIGHT]

        # Check if component is roughly circular and appropriate size
        aspect = width / height if height > 0 else 0
        if min_dot_area < area < max_dot_area and 0.5 < aspect < 2.0:
            dot_count += 1

    return dot_count


def count_dots(die_roi):
    """
    Count the number of dots on a die using Hough Circle Detection
    and Connected Components Analysis.

    Parameters:
    -----------
    die_roi : ndarray
        BGR image of the die region

    Returns:
    --------
    count : int
        Number of dots (1-6)
    """
    # Convert to grayscale
    gray = cv2.cvtColor(die_roi, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Try Hough Circle Detection first
    hough_count, circles = hough_circle_detection(gray, (w, h))

    # Also try Connected Components
    cc_count = connected_components_analysis(gray)

    # Use the more reasonable count
    # Dice have 1-6 dots, so prefer count in this range
    if 1 <= hough_count <= 6:
        count = hough_count
    elif 1 <= cc_count <= 6:
        count = cc_count
    else:
        # Take average if both are out of range
        count = max(1, min(6, (hough_count + cc_count) // 2))

    return count


def detect_dice_and_choose(frame):
    """
    Detect dice, count dots, and choose the die with the most dots.

    Returns the index (0, 1, or 2) of the best die.
    """
    # Detect dice regions
    dice_boxes = detect_dice_regions(frame)

    dot_counts = []

    for i, (x, y, w, h) in enumerate(dice_boxes):
        # Extract die region
        die_roi = frame[y:y+h, x:x+w]

        if die_roi.size == 0:
            dot_counts.append(0)
            continue

        # Count dots
        count = count_dots(die_roi)
        dot_counts.append(count)

        if DEBUG_MODE:
            cv2.imwrite(f"debug_die_{i}.jpg", die_roi)

    # Choose die with maximum dots
    best_die = int(np.argmax(dot_counts))

    print(f"Detected dots: {dot_counts}, choosing die {best_die} (key: {['A','S','D'][best_die]})")

    return best_die


def main(region=None):
    """Main game loop for Dice Game 1."""
    print("=" * 50)
    print("DICE GAME 1 BOT (Static Dice)")
    print("=" * 50)
    print("Starting in 3 seconds... Switch to game window!")
    print("Press Ctrl+C to stop")
    time.sleep(3)

    round_count = 0

    while True:
        try:
            # Take screenshot
            frame = take_screenshot(region)

            # Detect dice and choose best one
            die_index = detect_dice_and_choose(frame)

            # Press corresponding key
            keys = ['a', 's', 'd']
            press_key(keys[die_index])

            round_count += 1
            print(f"  Round {round_count} completed")

            # Wait before next round
            time.sleep(0.5)

        except KeyboardInterrupt:
            print(f"\nBot stopped after {round_count} rounds")
            break
        except Exception as e:
            print(f"Error: {e}")
            time.sleep(1)


if __name__ == "__main__":
    main(region=SCREEN_REGION)
