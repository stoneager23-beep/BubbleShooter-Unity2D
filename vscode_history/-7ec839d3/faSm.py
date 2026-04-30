import cv2
import matplotlib.pyplot as plt

# Load image in grayscale
img = cv2.imread("BMW.jpeg", cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Image not found!")
    exit()

# Apply Histogram Equalization
equalized = cv2.equalizeHist(img)

# -------------------------
# Display Results
# -------------------------

plt.figure(figsize=(10,8))

# Original Image
plt.subplot(2,2,1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis("off")

# Histogram of Original Image
plt.subplot(2,2,2)
plt.hist(img.ravel(), 256)
plt.title("Histogram of Original")

# Equalized Image
plt.subplot(2,2,3)
plt.imshow(equalized, cmap='gray')
plt.title("Equalized Image")
plt.axis("off")

# Histogram of Equalized Image
plt.subplot(2,2,4)
plt.hist(equalized.ravel(), 256)
plt.title("Histogram of Equalized")

plt.tight_layout()

# Save output for lab report
plt.savefig("lab06_output.png", dpi=300)

plt.show()