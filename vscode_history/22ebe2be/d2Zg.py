import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load grayscale image
img = cv2.imread("BMW.jpeg", cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Image not found!")
    exit()

print("Image loaded:", img.shape)

# ----------------------------
# Task 2 & 3: Gaussian Noise
# ----------------------------

# Standard deviation = 10
gauss10 = np.random.normal(0, 10, img.shape)
gaussian10 = np.clip(img + gauss10, 0, 255).astype(np.uint8)

# Standard deviation = 25
gauss25 = np.random.normal(0, 25, img.shape)
gaussian25 = np.clip(img + gauss25, 0, 255).astype(np.uint8)

# Standard deviation = 50
gauss50 = np.random.normal(0, 50, img.shape)
gaussian50 = np.clip(img + gauss50, 0, 255).astype(np.uint8)

# ----------------------------
# Task 4 & 5: Salt and Pepper
# ----------------------------

# Probability 0.02
sp1 = img.copy()
prob1 = 0.02
rand1 = np.random.rand(*img.shape)

sp1[rand1 < prob1] = 0
sp1[rand1 > 1 - prob1] = 255

# Probability 0.05
sp2 = img.copy()
prob2 = 0.05
rand2 = np.random.rand(*img.shape)

sp2[rand2 < prob2] = 0
sp2[rand2 > 1 - prob2] = 255

# ----------------------------
# Display Results
# ----------------------------

titles = [
    "Original Image",
    "Gaussian Noise (std=10)",
    "Gaussian Noise (std=25)",
    "Gaussian Noise (std=50)",
    "Salt & Pepper (prob=0.02)",
    "Salt & Pepper (prob=0.05)"
]

images = [img, gaussian10, gaussian25, gaussian50, sp1, sp2]

plt.figure(figsize=(15,8))

for i in range(6):
    plt.subplot(2,3,i+1)
    plt.imshow(images[i], cmap="gray")
    plt.title(titles[i])
    plt.axis("off")

plt.suptitle("Lab 04 – Image Noise (Gaussian & Salt Pepper)", fontsize=14)

plt.tight_layout()

# Save output image for report
plt.savefig("lab04_output.png", dpi=300)

plt.show()