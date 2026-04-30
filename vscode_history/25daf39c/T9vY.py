import cv2
import numpy as np
import matplotlib.pyplot as plt
import os


path = os.path.join(os.getcwd(), "BMW.png")
img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Image not found!")
    exit()
else:
    print("Image loaded successfully:", img.shape)
negative = 255 - img

log_img = np.uint8(255 * (np.log1p(img.astype(np.float32)) / np.log(256)))

def gamma_correction(image, gamma):
    normalized = image.astype(np.float32) / 255.0
    corrected = np.power(normalized, gamma)
    return np.uint8(corrected * 255)

gamma_05 = gamma_correction(img, 0.5)
gamma_10 = gamma_correction(img, 1.0)
gamma_20 = gamma_correction(img, 2.0)

titles = [
    "Original",
    "Negative (Task 1)",
    "Log Transform (Task 2)",
    "Gamma = 0.5 – Brighter (Task 3)",
    "Gamma = 1.0 – No Change (Task 3)",
    "Gamma = 2.0 – Darker (Task 3)",
]
images = [img, negative, log_img, gamma_05, gamma_10, gamma_20]

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle("Lab 03 – Intensity Transformations (BMW Image)", fontsize=14, fontweight="bold")

for ax, image, title in zip(axes.flatten(), images, titles):
    ax.imshow(image, cmap="gray")
    ax.set_title(title, fontsize=10)
    ax.axis("off")

plt.tight_layout()
plt.savefig("lab03_output.png", dpi=150)
plt.show()