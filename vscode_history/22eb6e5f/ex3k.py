import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image in grayscale
img = cv2.imread("BMW.jpeg", cv2.IMREAD_GRAYSCALE)

# Check if image loaded
if img is None:
    print("Image not found!")
    exit()

print("Image loaded successfully:", img.shape)

# ---------------------------
# Task 1: Negative Transformation
# ---------------------------
negative = 255 - img

# ---------------------------
# Task 2: Log Transformation
# ---------------------------
log_img = np.uint8(255 * (np.log1p(img.astype(np.float32)) / np.log(256)))

# ---------------------------
# Task 3: Gamma Correction
# ---------------------------

def gamma_correction(image, gamma):
    normalized = image.astype(np.float32) / 255.0
    corrected = np.power(normalized, gamma)
    return np.uint8(corrected * 255)

gamma_05 = gamma_correction(img, 0.5)
gamma_10 = gamma_correction(img, 1.0)
gamma_20 = gamma_correction(img, 2.0)

# ---------------------------
# Display Results
# ---------------------------

titles = [
    "Original Image",
    "Negative Transformation",
    "Log Transformation",
    "Gamma = 0.5 (Brighter)",
    "Gamma = 1.0 (Same)",
    "Gamma = 2.0 (Darker)"
]

images = [img, negative, log_img, gamma_05, gamma_10, gamma_20]

plt.figure(figsize=(15,8))

for i in range(6):
    plt.subplot(2,3,i+1)
    plt.imshow(images[i], cmap="gray")
    plt.title(titles[i])
    plt.axis("off")

plt.suptitle("Lab 03 – Intensity Transformations", fontsize=14)

plt.tight_layout()

# Save output image for lab report
plt.savefig("lab03_output.png", dpi=300)

plt.show()