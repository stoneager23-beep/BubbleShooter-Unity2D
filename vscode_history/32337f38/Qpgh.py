import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# ─────────────────────────────────────────────
#  SETUP: Load image
# ─────────────────────────────────────────────
img_path = "BMW.jpeg"  

img_gray  = cv2.imread(img_path, 0)       # Grayscale
img_color = cv2.imread(img_path)          # BGR color

if img_gray is None:
    print("Image not found! Creating a demo image with uneven lighting...")
    img_gray = np.zeros((300, 400), dtype=np.uint8)
    # Gradient background to simulate uneven lighting
    for i in range(300):
        img_gray[i, :] = int((i / 300) * 180)
    # Add some shapes/text
    cv2.rectangle(img_gray, (50,  50),  (150, 150), 230, -1)
    cv2.circle(img_gray,    (250, 150), 70,  200,   -1)
    cv2.rectangle(img_gray, (300, 200), (380, 280), 210, -1)
    img_color = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

os.makedirs("output", exist_ok=True)

# ═══════════════════════════════════════════════════════════════════
# TASK 1: Global threshold with different values (50, 100, 150, 200)
# ═══════════════════════════════════════════════════════════════════
print("Task 1: Global threshold at 50, 100, 150, 200")

plt.figure(figsize=(14, 4))
plt.suptitle("Task 1: Global Thresholding at Different Values", fontsize=14, fontweight='bold')

plt.subplot(1, 5, 1)
plt.imshow(img_gray, cmap='gray')
plt.title("Original")
plt.axis('off')

for i, thresh_val in enumerate([50, 100, 150, 200]):
    _, t = cv2.threshold(img_gray, thresh_val, 255, cv2.THRESH_BINARY)
    plt.subplot(1, 5, i + 2)
    plt.imshow(t, cmap='gray')
    plt.title(f"Threshold = {thresh_val}")
    plt.axis('off')

plt.tight_layout()
plt.savefig("output/task1_global_thresh_values.png", dpi=150)
plt.show()
print("  → Lower threshold: more white pixels (more foreground)")
print("  → Higher threshold: less white pixels (stricter foreground)\n")


# ═══════════════════════════════════════════════════════════════════
# TASK 2: Correct the code error and run successfully
# ═══════════════════════════════════════════════════════════════════
print("Task 2: Fixed code error")

# ─── BUGGY code from lab manual ───────────────────────────────────
# thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
#
# BUG: cv2.threshold() returns TWO values: (retval, thresholded_image)
# The code stores both in `thresh`, so plotting thresh shows a tuple — not an image.
#
# ─── FIXED code ───────────────────────────────────────────────────
_, thresh_fixed = cv2.threshold(img_gray, 127, 255, cv2.THRESH_BINARY)

adaptive_fixed = cv2.adaptiveThreshold(
    img_gray, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    11, 2
)

plt.figure(figsize=(10, 4))
plt.suptitle("Task 2: Corrected Code (Global + Adaptive)", fontsize=14, fontweight='bold')

plt.subplot(1, 3, 1)
plt.imshow(img_gray, cmap='gray')
plt.title("Original")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(thresh_fixed, cmap='gray')
plt.title("Global Threshold\n(Fixed: _, thresh = ...)")
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(adaptive_fixed, cmap='gray')
plt.title("Adaptive Threshold\n(No change needed)")
plt.axis('off')

plt.tight_layout()
plt.savefig("output/task2_fixed_code.png", dpi=150)
plt.show()
print("  → BUG: cv2.threshold() returns (retval, image) — must unpack with: _, thresh = cv2.threshold(...)\n")


# ═══════════════════════════════════════════════════════════════════
# TASK 3: Convert color image to grayscale and apply thresholding
# ═══════════════════════════════════════════════════════════════════
print("Task 3: Color → Grayscale → Thresholding")

gray_from_color = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
_, t3_global   = cv2.threshold(gray_from_color, 127, 255, cv2.THRESH_BINARY)
t3_adaptive    = cv2.adaptiveThreshold(
    gray_from_color, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY, 11, 2
)

color_rgb = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(12, 4))
plt.suptitle("Task 3: Color → Grayscale → Thresholding", fontsize=14, fontweight='bold')

for i, (img, title) in enumerate(zip(
    [color_rgb, gray_from_color, t3_global, t3_adaptive],
    ["Original (Color)", "Converted Grayscale", "Global Threshold", "Adaptive Threshold"]
)):
    plt.subplot(1, 4, i + 1)
    plt.imshow(img, cmap='gray' if i > 0 else None)
    plt.title(title)
    plt.axis('off')

plt.tight_layout()
plt.savefig("output/task3_color_to_gray_threshold.png", dpi=150)
plt.show()
print("  → cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) required before thresholding\n")


# ═══════════════════════════════════════════════════════════════════
# TASK 4: Compare Global vs Adaptive threshold outputs
# ═══════════════════════════════════════════════════════════════════
print("Task 4: Global vs Adaptive comparison")

_, t4_global  = cv2.threshold(img_gray, 127, 255, cv2.THRESH_BINARY)
t4_adaptive   = cv2.adaptiveThreshold(
    img_gray, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY, 11, 2
)

plt.figure(figsize=(12, 4))
plt.suptitle("Task 4: Global vs Adaptive Threshold Comparison", fontsize=14, fontweight='bold')

plt.subplot(1, 3, 1)
plt.imshow(img_gray, cmap='gray')
plt.title("Original")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(t4_global, cmap='gray')
plt.title("Global (value=127)\nOne threshold for whole image")
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(t4_adaptive, cmap='gray')
plt.title("Adaptive (Gaussian)\nDynamic per-region threshold")
plt.axis('off')

plt.tight_layout()
plt.savefig("output/task4_global_vs_adaptive.png", dpi=150)
plt.show()

print("""
  COMPARISON TABLE:
  ┌────────────────────┬──────────────────────────┬──────────────────────────────┐
  │ Feature            │ Global Threshold         │ Adaptive Threshold           │
  ├────────────────────┼──────────────────────────┼──────────────────────────────┤
  │ Threshold Type     │ Fixed (single value)     │ Dynamic (per region)         │
  │ Lighting           │ Works on uniform only    │ Handles uneven lighting      │
  │ Accuracy           │ Low for complex images   │ High for real-world images   │
  │ Speed              │ Fast                     │ Slower                       │
  │ Best for           │ Simple, controlled images│ Documents, natural scenes    │
  └────────────────────┴──────────────────────────┴──────────────────────────────┘
""")


# ═══════════════════════════════════════════════════════════════════
# TASK 5: Explain why adaptive gives better results in uneven lighting
# ═══════════════════════════════════════════════════════════════════
print("Task 5: Uneven lighting demonstration")

# Simulate an image with uneven lighting (dark left, bright right)
h, w = img_gray.shape
uneven = img_gray.copy().astype(np.float64)
gradient = np.linspace(0.3, 1.0, w)     # brightness gradient left → right
uneven = np.clip(uneven * gradient, 0, 255).astype(np.uint8)

_, t5_global   = cv2.threshold(uneven, 127, 255, cv2.THRESH_BINARY)
t5_adaptive    = cv2.adaptiveThreshold(
    uneven, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY, 11, 2
)

plt.figure(figsize=(12, 4))
plt.suptitle("Task 5: Uneven Lighting — Global vs Adaptive", fontsize=14, fontweight='bold')

plt.subplot(1, 3, 1)
plt.imshow(uneven, cmap='gray')
plt.title("Uneven Lit Image\n(Dark left → Bright right)")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(t5_global, cmap='gray')
plt.title("Global Threshold\nFails on dark side")
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(t5_adaptive, cmap='gray')
plt.title("Adaptive Threshold\nWorks on both sides")
plt.axis('off')

plt.tight_layout()
plt.savefig("output/task5_uneven_lighting.png", dpi=150)
plt.show()
print("""
  WHY adaptive is better in uneven lighting:
  - Global uses ONE fixed threshold (e.g. 127) for ALL pixels
  - In dark regions: most pixels < 127 → entire region goes black (details lost)
  - Adaptive calculates threshold per 11×11 block using local pixel values
  - In dark regions: local average is low → threshold adjusts lower → details preserved
  - Formula: threshold = LocalWeightedMean − C
  - This means the threshold "follows" the lighting across the image
""")


# ═══════════════════════════════════════════════════════════════════
# TASK 6: Observe effect of changing threshold value (80, 127, 150, 180)
# ═══════════════════════════════════════════════════════════════════
print("Task 6: Threshold values 80, 127, 150, 180")

plt.figure(figsize=(14, 4))
plt.suptitle("Task 6: Effect of Different Threshold Values", fontsize=14, fontweight='bold')

plt.subplot(1, 5, 1)
plt.imshow(img_gray, cmap='gray')
plt.title("Original")
plt.axis('off')

for i, val in enumerate([80, 127, 150, 180]):
    _, t = cv2.threshold(img_gray, val, 255, cv2.THRESH_BINARY)
    plt.subplot(1, 5, i + 2)
    plt.imshow(t, cmap='gray')
    plt.title(f"T = {val}")
    plt.axis('off')

plt.tight_layout()
plt.savefig("output/task6_threshold_value_effect.png", dpi=150)
plt.show()
print("  → T=80:  Very sensitive → most pixels become white")
print("  → T=127: Balanced (midpoint of 0–255)")
print("  → T=150: Stricter → fewer white pixels")
print("  → T=180: Very strict → only brightest pixels remain white\n")


# ═══════════════════════════════════════════════════════════════════
# TASK 7: Adaptive threshold with different block sizes (7, 11, 15, 21)
# ═══════════════════════════════════════════════════════════════════
print("Task 7: Adaptive threshold with block sizes 7, 11, 15, 21")

plt.figure(figsize=(14, 4))
plt.suptitle("Task 7: Adaptive Threshold — Block Size Effect", fontsize=14, fontweight='bold')

plt.subplot(1, 5, 1)
plt.imshow(img_gray, cmap='gray')
plt.title("Original")
plt.axis('off')

for i, bsize in enumerate([7, 11, 15, 21]):
    t = cv2.adaptiveThreshold(
        img_gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        bsize, 2
    )
    plt.subplot(1, 5, i + 2)
    plt.imshow(t, cmap='gray')
    plt.title(f"Block = {bsize}×{bsize}")
    plt.axis('off')

plt.tight_layout()
plt.savefig("output/task7_adaptive_block_sizes.png", dpi=150)
plt.show()
print("  → Smaller block (7):  captures fine local details, more noise")
print("  → Larger block (21):  smoother result, misses fine texture\n")


# ═══════════════════════════════════════════════════════════════════
# TASK 8: Adaptive Mean vs Adaptive Gaussian comparison
# ═══════════════════════════════════════════════════════════════════
print("Task 8: Adaptive Mean vs Gaussian threshold")

t8_mean = cv2.adaptiveThreshold(
    img_gray, 255,
    cv2.ADAPTIVE_THRESH_MEAN_C,      # Simple average of block
    cv2.THRESH_BINARY,
    11, 2
)

t8_gaussian = cv2.adaptiveThreshold(
    img_gray, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,  # Gaussian weighted average
    cv2.THRESH_BINARY,
    11, 2
)

# Difference map to highlight where they disagree
diff = cv2.absdiff(t8_mean, t8_gaussian)

plt.figure(figsize=(12, 4))
plt.suptitle("Task 8: Adaptive Mean vs Gaussian Method", fontsize=14, fontweight='bold')

plt.subplot(1, 4, 1)
plt.imshow(img_gray, cmap='gray')
plt.title("Original")
plt.axis('off')

plt.subplot(1, 4, 2)
plt.imshow(t8_mean, cmap='gray')
plt.title("Adaptive Mean\n(Simple average)")
plt.axis('off')

plt.subplot(1, 4, 3)
plt.imshow(t8_gaussian, cmap='gray')
plt.title("Adaptive Gaussian\n(Weighted average)")
plt.axis('off')

plt.subplot(1, 4, 4)
plt.imshow(diff, cmap='hot')
plt.title("Difference Map\n(Where they differ)")
plt.axis('off')

plt.tight_layout()
plt.savefig("output/task8_mean_vs_gaussian.png", dpi=150)
plt.show()
print("""
  MEAN vs GAUSSIAN:
  - Mean:     Threshold = simple average of all pixels in block − C
              Faster but equal weight to all neighbors (including far ones)
  - Gaussian: Threshold = weighted sum where center pixels matter more − C
              Slightly slower but smoother, less noise-sensitive
              More accurate for natural images
""")


# ═══════════════════════════════════════════════════════════════════
# TASK 9: Save all outputs using cv2.imwrite()
# ═══════════════════════════════════════════════════════════════════
print("Task 9: Saving all outputs with cv2.imwrite()")

_, t_50  = cv2.threshold(img_gray, 50,  255, cv2.THRESH_BINARY)
_, t_100 = cv2.threshold(img_gray, 100, 255, cv2.THRESH_BINARY)
_, t_150 = cv2.threshold(img_gray, 150, 255, cv2.THRESH_BINARY)
_, t_200 = cv2.threshold(img_gray, 200, 255, cv2.THRESH_BINARY)
_, t_127 = cv2.threshold(img_gray, 127, 255, cv2.THRESH_BINARY)
adapt_gauss = cv2.adaptiveThreshold(img_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
adapt_mean  = cv2.adaptiveThreshold(img_gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,     cv2.THRESH_BINARY, 11, 2)

outputs = {
    "output/thresh_50.jpg":           t_50,
    "output/thresh_100.jpg":          t_100,
    "output/thresh_150.jpg":          t_150,
    "output/thresh_200.jpg":          t_200,
    "output/thresh_global_127.jpg":   t_127,
    "output/thresh_adaptive_gauss.jpg": adapt_gauss,
    "output/thresh_adaptive_mean.jpg":  adapt_mean,
}

for path, image in outputs.items():
    success = cv2.imwrite(path, image)
    status = "✓ Saved" if success else "✗ Failed"
    print(f"  {status}: {path}")

print("\nAll tasks complete! Check the 'output/' folder for saved images.")