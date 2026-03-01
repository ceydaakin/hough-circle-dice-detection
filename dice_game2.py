"""
BLG453E Computer Vision Homework 3 - Part 2: Dice Game 2 (Rotating Dice)
========================================================================

This script plays Dice Game 2 (rotating dice) using:
- Harris Corner Detection to find the top face corners
- Perspective Transform (warpPerspective) to flatten the top surface
- Hough Circle Detection to count dots
- Connected Components Analysis as a fallback
- Multiple screenshots for more reliable detection

Controls: Press A, S, or D to select left, middle, or right die.

Usage: python dice_game2.py
"""

import pyautogui
import cv2
import numpy as np
import time
from collections import Counter

# Disable pyautogui fail-safe
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05

SCREEN_REGION = None  # Set to (left, top, width, height) to capture specific region
DEBUG_MODE = False  # Set to True to save debug images
NUM_SAMPLES = 3  # Number of screenshots to take for averaging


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

        # Filter for reasonable sizes
        min_area = (img_width * img_height) * 0.005
        max_area = (img_width * img_height) * 0.15

        if 0.5 < aspect < 2.0 and min_area < area < max_area:
            dice_boxes.append((x, y, w, h))

    # Sort left to right
    dice_boxes = sorted(dice_boxes, key=lambda b: b[0])

    # Fallback if not exactly 3 dice detected
    if len(dice_boxes) != 3:
        h, w = frame.shape[:2]
        step = w // 3
        dice_boxes = [
            (i * step + step // 6, h // 4, step * 2 // 3, h // 2)
            for i in range(3)
        ]

    return dice_boxes


def harris_corner_detection(roi):
    """
    Use Harris corner detection to find corners of the die's top face.

    Parameters:
    -----------
    roi : ndarray
        BGR image of the die region

    Returns:
    --------
    corners : list of (x, y) tuples
        Detected corner points, or None if not enough corners found
    """
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Harris corner detection
    dst = cv2.cornerHarris(np.float32(gray), blockSize=2, ksize=3, k=0.04)

    # Dilate to enhance corners
    dst = cv2.dilate(dst, None)

    # Threshold to get corner points
    threshold = 0.01 * dst.max()
    corner_mask = (dst > threshold).astype(np.uint8) * 255

    # Find connected components (corner clusters)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(corner_mask)

    if num_labels < 5:  # Need at least 4 corners + background
        return None

    # Get corner centroids (skip background at index 0)
    corners = centroids[1:]

    # Sort by strength (area of corner cluster as proxy)
    corner_strengths = [(i, stats[i+1, cv2.CC_STAT_AREA]) for i in range(len(corners))]
    corner_strengths.sort(key=lambda x: x[1], reverse=True)

    # Take top 4 corners
    top_corners = [corners[corner_strengths[i][0]] for i in range(min(4, len(corners)))]

    if len(top_corners) < 4:
        return None

    return np.array(top_corners, dtype=np.float32)


def order_corners(corners):
    """
    Order corner points as: top-left, top-right, bottom-right, bottom-left.

    Parameters:
    -----------
    corners : ndarray
        Array of 4 corner points

    Returns:
    --------
    ordered : ndarray
        Corners in consistent order
    """
    # Sum of coordinates: smallest = top-left, largest = bottom-right
    s = corners.sum(axis=1)
    # Difference of coordinates: smallest = top-right, largest = bottom-left
    d = np.diff(corners, axis=1).flatten()

    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = corners[np.argmin(s)]  # Top-left
    ordered[1] = corners[np.argmin(d)]  # Top-right
    ordered[2] = corners[np.argmax(s)]  # Bottom-right
    ordered[3] = corners[np.argmax(d)]  # Bottom-left

    return ordered


def get_perspective_transform(roi):
    """
    Apply perspective transform to flatten the top face of a rotating die.

    Uses Harris corner detection to find the quadrilateral of the top face,
    then applies warpPerspective to get a flat view.

    Parameters:
    -----------
    roi : ndarray
        BGR image of the die region

    Returns:
    --------
    warped : ndarray or None
        Flattened image of the top face, or None if transform failed
    """
    # Detect corners using Harris
    corners = harris_corner_detection(roi)

    if corners is None:
        return None

    # Order corners consistently
    ordered = order_corners(corners)

    # Define destination points (square output)
    output_size = 80
    dst_pts = np.array([
        [0, 0],
        [output_size - 1, 0],
        [output_size - 1, output_size - 1],
        [0, output_size - 1]
    ], dtype=np.float32)

    # Compute perspective transform matrix
    M = cv2.getPerspectiveTransform(ordered, dst_pts)

    # Apply warp
    warped = cv2.warpPerspective(roi, M, (output_size, output_size))

    return warped


def hough_circle_detection(roi_gray, roi_size):
    """
    Implement Hough Circle Detection to count dots.
    """
    w, h = roi_size

    blurred = cv2.GaussianBlur(roi_gray, (9, 9), 2)

    min_radius = max(3, w // 20)
    max_radius = max(10, w // 5)
    min_dist = max(min_radius * 2, w // 8)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_dist,
        param1=50,
        param2=15,
        minRadius=min_radius,
        maxRadius=max_radius
    )

    if circles is not None:
        # Filter by intensity (dots should be darker)
        valid_count = 0
        for circle in circles[0]:
            cx, cy, r = int(circle[0]), int(circle[1]), int(circle[2])
            if 0 <= cx < w and 0 <= cy < h:
                intensity = blurred[cy, cx]
                if intensity < 150:
                    valid_count += 1
        return valid_count

    return 0


def connected_components_analysis(roi_gray):
    """
    Use connected components analysis to count dots as fallback.
    """
    # Adaptive thresholding
    thresh = cv2.adaptiveThreshold(
        roi_gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11, 2
    )

    # Morphological cleanup
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # Connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh)

    roi_area = roi_gray.shape[0] * roi_gray.shape[1]
    min_dot_area = roi_area * 0.005
    max_dot_area = roi_area * 0.1

    dot_count = 0
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        width = stats[i, cv2.CC_STAT_WIDTH]
        height = stats[i, cv2.CC_STAT_HEIGHT]

        aspect = width / height if height > 0 else 0
        if min_dot_area < area < max_dot_area and 0.4 < aspect < 2.5:
            dot_count += 1

    return dot_count


def count_dots_rotating(die_roi):
    """
    Count dots on a rotating die using perspective transform.

    Parameters:
    -----------
    die_roi : ndarray
        BGR image of the die region

    Returns:
    --------
    count : int
        Number of dots (1-6)
    """
    # Try to get flattened top face using perspective transform
    warped = get_perspective_transform(die_roi)

    if warped is not None:
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
    else:
        # Fallback: use original ROI
        gray = cv2.cvtColor(die_roi, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

    # Try Hough Circle Detection
    hough_count = hough_circle_detection(gray, (w, h))

    # Also try Connected Components
    cc_count = connected_components_analysis(gray)

    # Use the more reasonable count
    if 1 <= hough_count <= 6:
        count = hough_count
    elif 1 <= cc_count <= 6:
        count = cc_count
    else:
        count = max(1, min(6, (hough_count + cc_count) // 2))

    return count


def detect_dice_and_choose_single(frame):
    """
    Process a single frame and return dot counts for each die.
    """
    dice_boxes = detect_dice_regions(frame)

    dot_counts = []

    for i, (x, y, w, h) in enumerate(dice_boxes):
        die_roi = frame[y:y+h, x:x+w]

        if die_roi.size == 0:
            dot_counts.append(0)
            continue

        count = count_dots_rotating(die_roi)
        dot_counts.append(count)

        if DEBUG_MODE:
            cv2.imwrite(f"debug_rotating_die_{i}.jpg", die_roi)

    return dot_counts


def detect_dice_and_choose(frame):
    """
    Take multiple samples and use voting to determine dot counts.

    For rotating dice, taking multiple samples and using majority voting
    can improve reliability.
    """
    all_counts = [[], [], []]

    # Take multiple samples
    for sample in range(NUM_SAMPLES):
        counts = detect_dice_and_choose_single(frame)
        for i, count in enumerate(counts):
            if i < 3:
                all_counts[i].append(count)

        if sample < NUM_SAMPLES - 1:
            time.sleep(0.1)  # Small delay between samples
            frame = take_screenshot()

    # Use mode (most common value) for each die
    final_counts = []
    for counts in all_counts:
        if counts:
            counter = Counter(counts)
            final_counts.append(counter.most_common(1)[0][0])
        else:
            final_counts.append(0)

    best_die = int(np.argmax(final_counts))

    print(f"Detected dots: {final_counts}, choosing die {best_die} (key: {['A','S','D'][best_die]})")

    return best_die


def main(region=None):
    """Main game loop for Dice Game 2 (rotating dice)."""
    print("=" * 50)
    print("DICE GAME 2 BOT (Rotating Dice)")
    print("=" * 50)
    print("Using perspective transform for rotating dice")
    print(f"Taking {NUM_SAMPLES} samples per round for accuracy")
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
