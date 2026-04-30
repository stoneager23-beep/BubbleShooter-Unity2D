import cv2
import numpy as np
import matplotlib.pyplot as plt


img_bgr = cv2.imread("BMW.jpeg")

if img_bgr is None:
    print("Image not found!")
    exit()

img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)




mean = cv2.blur(img, (5,5))


gaussian = cv2.GaussianBlur(img, (5,5), 0)


median = cv2.medianBlur(img, 5)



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


plt.savefig("lab05_output.png", dpi=300)

plt.show()