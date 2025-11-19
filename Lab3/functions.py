import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime

def Blur(image, size=5, sigma=3):
    blurred = cv2.GaussianBlur(image, (size, size), sigma)
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title("Original")
    plt.axis("off")
    plt.subplot(1, 2, 2)
    plt.imshow(blurred)
    plt.title("Gaussian Blur")
    plt.axis("off")
    plt.show()
    return blurred
def KMeans(image, k=4, attempts=10):
    Z = image.reshape((-1, 3))
    Z = np.float32(Z)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)

    ret, label, center = cv2.kmeans(Z, k, None, criteria, attempts, cv2.KMEANS_RANDOM_CENTERS)
    center = np.uint8(center)
    res = center[label.flatten()]
    clustered_image = res.reshape((image.shape))

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(clustered_image)
    plt.title(f"K-Means (k={k})")
    plt.axis("off")

    plt.show()
    return clustered_image
def EnhanceContrast(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    cl = clahe.apply(l)

    merged = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(enhanced)
    plt.title("Enhanced Contrast")
    plt.axis("off")

    plt.show()

    return enhanced
def RemoveColor(image, target_hsv=(0, 255, 255), hue_tolerance=25, sv_tolerance=200):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.int16)

    h, s, v = cv2.split(hsv)
    H0, S0, V0 = target_hsv

    hue_diff = np.minimum(np.abs(h - H0), 180 - np.abs(h - H0))

    dist = np.sqrt(
        (hue_diff / hue_tolerance) ** 2 +
        ((s - S0) / sv_tolerance) ** 2 +
        ((v - V0) / sv_tolerance) ** 2
    )

    mask = np.uint8(dist < 1) * 255

    mask_inv = cv2.bitwise_not(mask)
    result = cv2.bitwise_and(image, image, mask=mask_inv)

    plt.figure(figsize=(15, 6))
    plt.subplot(1, 3, 1)
    plt.imshow(image)
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(mask, cmap="gray")
    plt.title("Mask")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(result)
    plt.title("Color Removed")
    plt.axis("off")

    plt.show()

    return result
def CountAreasInPolygon(process_image, display_image, points, min_area=3, save_dir="."):
    if len(process_image.shape) == 3:
        gray = cv2.cvtColor(process_image, cv2.COLOR_RGB2GRAY)
    else:
        gray = process_image.copy()

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    mask = np.zeros_like(binary)
    pts = np.array(points, np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [pts], 255)

    masked = cv2.bitwise_and(binary, mask)

    contours, _ = cv2.findContours(masked, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    buildings = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]
    count = len(buildings)

    vis_proc = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    vis_disp = display_image.copy()

    cv2.polylines(vis_proc, [pts], True, (0, 255, 0), 1)
    cv2.polylines(vis_disp, [pts], True, (0, 255, 0), 1)

    cv2.drawContours(vis_proc, buildings, -1, (0, 0, 255), 1)  # синій контур
    cv2.drawContours(vis_disp, buildings, -1, (0, 0, 255), 1)  # синій контур

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(vis_proc)
    plt.title(f"Areas found: {count}")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(vis_disp)
    plt.title("Result Visualization")
    plt.axis("off")

    plt.show()

    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path_proc = os.path.join(save_dir, f"processed_{timestamp}.png")
    save_path_disp = os.path.join(save_dir, f"visualized_{timestamp}.png")

    cv2.imwrite(save_path_proc, cv2.cvtColor(vis_proc, cv2.COLOR_RGB2BGR))
    cv2.imwrite(save_path_disp, cv2.cvtColor(vis_disp, cv2.COLOR_RGB2BGR))

    return count, vis_proc, vis_disp
def IncreaseSaturation(image, saturation_scale=1.5):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)

    s *= saturation_scale
    s = np.clip(s, 0, 255)

    hsv_enhanced = cv2.merge((h, s, v)).astype(np.uint8)
    enhanced = cv2.cvtColor(hsv_enhanced, cv2.COLOR_HSV2RGB)

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(enhanced)
    plt.title("Increased Saturation")
    plt.axis("off")

    plt.show()

    return enhanced
