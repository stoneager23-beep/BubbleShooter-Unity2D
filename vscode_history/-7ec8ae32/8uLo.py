import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image
img_bgr = cv2.imread("BMW.jpeg")

if img_bgr is None:
    print("Image not found!")
    exit()

# Convert BGR to RGB (for correct matplotlib display)
img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

# -----------------------
# Apply Smoothing Filters
# -----------------------

# Mean Blur
mean = cv2.blur(img, (5,5))

# Gaussian Blur
gaussian = cv2.GaussianBlur(img, (5,5), 0)

# Median Blur
median = cv2.medianBlur(img, 5)

# -----------------------
# Display Results
# -----------------------

fig, axes = plt.subplots(2, 2, figsize=(12,10))

fig.suptitle("Lab 05 – Smoothing Filters", fontsize=18, fontweight="bold")

images = [
    (img, "Original Image"),
    (mean, "Mean Blur (5x5)"),
    (gaussian, "Gaussian Blur (5x5)"),
    (median, "Median Blur")
]

for ax, (image, title) in zip(axes.flatten(), images):
    ax.imshow(image)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()

# Save output image for report
plt.savefig("lab05_output.png", dpi=300)

plt.show()