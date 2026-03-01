# Part 2: Dice Game

BLG453E Computer Vision Homework 3 - Part 2

## Description

Automatically play a dice game by detecting and counting dots on dice using computer vision techniques.

## Games

### Game 1: Static Dice
- Dice are stationary (not rotating)
- Uses edge detection to locate dice
- **Hough Circle Detection** to count dots
- Connected Components Analysis as fallback

### Game 2: Rotating Dice
- Dice are randomly rotating
- **Harris Corner Detection** to find top face corners
- **Perspective Transform** (`cv2.warpPerspective`) to flatten the top surface
- Hough Circle Detection on the flattened image
- Multiple samples with voting for robustness

## Requirements

```
opencv-python
numpy
pyautogui
```

## Installation

```bash
pip install opencv-python numpy pyautogui
```

## Usage

```bash
# For static dice (Game 1)
python dice_game1.py

# For rotating dice (Game 2)
python dice_game2.py
```

## Controls

The bot simulates keyboard presses:
- `A` - Select left die
- `S` - Select middle die
- `D` - Select right die

## Algorithm

### Game 1 (Static)
1. Take screenshot using pyautogui
2. Detect dice regions using edge detection
3. For each die, apply Hough Circle Detection to count dots
4. Use Connected Components as fallback
5. Press key for die with maximum dots

### Game 2 (Rotating)
1. Take multiple screenshots for reliability
2. Detect dice regions
3. Use Harris Corner Detection to find top face corners
4. Apply perspective transform to flatten the view
5. Count dots using Hough Circle Detection
6. Use majority voting across samples
7. Press key for die with maximum dots

## Notes

- Run the game executable first, then start the bot
- The bot needs 2-3 seconds to switch to the game window
- Press Ctrl+C to stop the bot
