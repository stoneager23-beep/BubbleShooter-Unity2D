import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# ─────────────────────────────────────────────
#  SETUP: Load image (grayscale + color)
# ─────────────────────────────────────────────
img_path = "BMW.jpeg"  # Change this path if needed

img_gray = cv2.imread(img_path, 0)           # Grayscale
img_color = cv2.imread(img_path)             # BGR color

if img_gray is None:
    print("Image not found! Creating a sample gradient image for demo...")
    img_gray = np.zeros((300, 300), dtype=np.uint8)
    cv2.rectangle(img_gray, (50, 50), (250, 250), 200, -1)
    cv2.circle(img_gray, (150, 150), 80, 100, 5)
    cv2.imwrite("sample_demo.jpg", img_gray)
    img_color = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

os.makedirs("output", exist_ok=True)

# ═══════════════════════════════════════════════════════════════════
# TASK 1: Apply Sobel Y and compare with Sobel X
# ═══════════════════════════════════════════════════════════════════
print("Task 1: Sobel X vs Sobel Y")

sobelx = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
sobely = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)

sobelx_abs = np.uint8(np.absolute(sobelx))
sobely_abs = np.uint8(np.absolute(sobely))

plt.figure(figsize=(12, 4))
plt.suptitle("Task 1: Sobel X vs Sobel Y", fontsize=14, fontweight='bold')

plt.subplot(1, 3, 1)
plt.imshow(img_gray, cmap='gray')
plt.title("Original")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(sobelx_abs, cmap='gray')
plt.title("Sobel X\n(Detects Vertical Edges)")
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(sobely_abs, cmap='gray')
plt.title("Sobel Y\n(Detects Horizontal Edges)")
plt.axis('off')

plt.tight_layout()
plt.savefig("output/task1_sobelx_vs_sobely.png", dpi=150)
plt.show()
print("  → Sobel X detects vertical edges (gradient in X direction)")
print("  → Sobel Y detects horizontal edges (gradient in Y direction)\n")


# ═══════════════════════════════════════════════════════════════════
# TASK 2: Change Sobel kernel size (ksize = 3, 5, 7) and observe
# ═══════════════════════════════════════════════════════════════════
print("Task 2: Sobel with different kernel sizes")

plt.figure(figsize=(12, 4))
plt.suptitle("Task 2: Sobel Kernel Size Comparison (ksize = 3, 5, 7)", fontsize=14, fontweight='bold')

for i, ksize in enumerate([3, 5, 7]):
    sobel_k = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=ksize)
    sobel_k = np.uint8(np.absolute(sobel_k))
    plt.subplot(1, 3, i + 1)
    plt.imshow(sobel_k, cmap='gray')
    plt.title(f"ksize = {ksize}")
    plt.axis('off')

plt.tight_layout()
plt.savefig("output/task2_sobel_ksize_comparison.png", dpi=150)
plt.show()
print("  → Larger ksize = smoother, thicker edges (more averaging)")
print("  → Smaller ksize = finer, sharper but noisier edges\n")


# ═══════════════════════════════════════════════════════════════════
# TASK 3: Convert color image to grayscale, then apply all filters
# ═══════════════════════════════════════════════════════════════════
print("Task 3: Color → Grayscale → Apply all filters")

gray_from_color = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)

t3_sobelx = np.uint8(np.absolute(cv2.Sobel(gray_from_color, cv2.CV_64F, 1, 0, ksize=3)))
t3_sobely = np.uint8(np.absolute(cv2.Sobel(gray_from_color, cv2.CV_64F, 0, 1, ksize=3)))
t3_lap    = np.uint8(np.absolute(cv2.Laplacian(gray_from_color, cv2.CV_64F)))

sharp_kernel = np.array([[0, -1, 0],
                          [-1, 5, -1],
                          [0, -1, 0]])
t3_sharp = cv2.filter2D(gray_from_color, -1, sharp_kernel)

color_rgb = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(14, 6))
plt.suptitle("Task 3: Color → Grayscale → All Filters Applied", fontsize=14, fontweight='bold')

for idx, (image, title) in enumerate(zip(
    [color_rgb, gray_from_color, t3_sobelx, t3_sobely, t3_lap, t3_sharp],
    ["Original (Color)", "Converted Grayscale", "Sobel X", "Sobel Y", "Laplacian", "Sharpened"]
)):
    plt.subplot(2, 3, idx + 1)
    plt.imshow(image, cmap='gray' if idx > 0 else None)
    plt.title(title)
    plt.axis('off')

plt.tight_layout()
plt.savefig("output/task3_color_to_gray_all_filters.png", dpi=150)
plt.show()
print("  → cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) converts color to grayscale\n")


# ═══════════════════════════════════════════════════════════════════
# TASK 4: Compare Sobel vs Laplacian — write differences
# ═══════════════════════════════════════════════════════════════════
print("Task 4: Sobel vs Laplacian comparison")

t4_sobel  = np.uint8(np.absolute(cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)))
t4_lap    = np.uint8(np.absolute(cv2.Laplacian(img_gray, cv2.CV_64F)))

plt.figure(figsize=(10, 4))
plt.suptitle("Task 4: Sobel vs Laplacian", fontsize=14, fontweight='bold')

plt.subplot(1, 3, 1)
plt.imshow(img_gray, cmap='gray')
plt.title("Original")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(t4_sobel, cmap='gray')
plt.title("Sobel (1st derivative)\nOne direction")
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(t4_lap, cmap='gray')
plt.title("Laplacian (2nd derivative)\nAll directions")
plt.axis('off')

plt.tight_layout()
plt.savefig("output/task4_sobel_vs_laplacian.png", dpi=150)
plt.show()

print("""
  DIFFERENCES — Sobel vs Laplacian:
  ┌─────────────────┬───────────────────────────┬──────────────────────────────────┐
  │ Property        │ Sobel                     │ Laplacian                        │
  ├─────────────────┼───────────────────────────┼──────────────────────────────────┤
  │ Derivative      │ 1st derivative            │ 2nd derivative                   │
  │ Direction       │ X or Y (one at a time)    │ All directions at once           │
  │ Noise Handling  │ Less sensitive to noise   │ More sensitive to noise          │
  │ Edge Thickness  │ Moderate, directional     │ Thinner but noisier edges        │
  │ Use case        │ Directional edge detection│ Blob/all-direction detection     │
  └─────────────────┴───────────────────────────┴──────────────────────────────────┘
""")


# ═══════════════════════════════════════════════════════════════════
# TASK 5: Identify which method gives thicker edges
# ═══════════════════════════════════════════════════════════════════
print("Task 5: Thick vs Thin edges comparison")

t5_sobelx = np.uint8(np.absolute(cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=5)))
t5_sobely = np.uint8(np.absolute(cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=5)))
t5_combined = cv2.addWeighted(t5_sobelx, 0.5, t5_sobely, 0.5, 0)
t5_lap = np.uint8(np.absolute(cv2.Laplacian(img_gray, cv2.CV_64F)))

plt.figure(figsize=(10, 4))
plt.suptitle("Task 5: Edge Thickness Comparison", fontsize=14, fontweight='bold')

plt.subplot(1, 3, 1)
plt.imshow(t5_combined, cmap='gray')
plt.title("Sobel Combined (ksize=5)\nThicker Edges")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(t5_lap, cmap='gray')
plt.title("Laplacian\nThinner but Noisier")
plt.axis('off')

plt.subplot(1, 3, 3)
diff = cv2.absdiff(t5_combined, t5_lap)
plt.imshow(diff, cmap='hot')
plt.title("Difference Map")
plt.axis('off')

plt.tight_layout()
plt.savefig("output/task5_edge_thickness.png", dpi=150)
plt.show()
print("  → Sobel with larger ksize gives THICKER edges")
print("  → Laplacian gives thinner edges but with more noise\n")


# ═══════════════════════════════════════════════════════════════════
# TASK 6: Explain why Laplacian is more sensitive to noise
# ═══════════════════════════════════════════════════════════════════
print("Task 6: Laplacian noise sensitivity demo")

noisy = img_gray.copy().astype(np.float64)
noise = np.random.normal(0, 15, img_gray.shape)
noisy = np.clip(noisy + noise, 0, 255).astype(np.uint8)

clean_sobel = np.uint8(np.absolute(cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)))
noisy_sobel = np.uint8(np.absolute(cv2.Sobel(noisy,    cv2.CV_64F, 1, 0, ksize=3)))
clean_lap   = np.uint8(np.absolute(cv2.Laplacian(img_gray, cv2.CV_64F)))
noisy_lap   = np.uint8(np.absolute(cv2.Laplacian(noisy,    cv2.CV_64F)))

plt.figure(figsize=(12, 6))
plt.suptitle("Task 6: Effect of Noise on Sobel vs Laplacian", fontsize=14, fontweight='bold')

for i, (img, title) in enumerate(zip(
    [clean_sobel, noisy_sobel, clean_lap, noisy_lap],
    ["Sobel (Clean)", "Sobel (Noisy)", "Laplacian (Clean)", "Laplacian (Noisy)"]
)):
    plt.subplot(2, 2, i + 1)
    plt.imshow(img, cmap='gray')
    plt.title(title)
    plt.axis('off')

plt.tight_layout()
plt.savefig("output/task6_laplacian_noise_sensitivity.png", dpi=150)
plt.show()
print("""
  WHY Laplacian is more noise sensitive:
  - Sobel uses 1st derivative → small changes in pixel = small gradient values
  - Laplacian uses 2nd derivative → amplifies rapid changes (noise = rapid change)
  - Noise causes sudden pixel jumps → 2nd derivative magnifies these jumps
  - Result: Laplacian on noisy image = lots of false edges everywhere
""")


# ═══════════════════════════════════════════════════════════════════
# TASK 7: Apply Gaussian Blur before edge detection
# ═══════════════════════════════════════════════════════════════════
print("Task 7: Gaussian Blur before edge detection")

blurred = cv2.GaussianBlur(img_gray, (5, 5), 0)

lap_no_blur   = np.uint8(np.absolute(cv2.Laplacian(img_gray, cv2.CV_64F)))
lap_with_blur = np.uint8(np.absolute(cv2.Laplacian(blurred,  cv2.CV_64F)))

sob_no_blur   = np.uint8(np.absolute(cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)))
sob_with_blur = np.uint8(np.absolute(cv2.Sobel(blurred,  cv2.CV_64F, 1, 0, ksize=3)))

plt.figure(figsize=(12, 6))
plt.suptitle("Task 7: Gaussian Blur Before Edge Detection", fontsize=14, fontweight='bold')

for i, (img, title) in enumerate(zip(
    [lap_no_blur, lap_with_blur, sob_no_blur, sob_with_blur],
    ["Laplacian (No Blur)", "Laplacian (With Blur)", "Sobel (No Blur)", "Sobel (With Blur)"]
)):
    plt.subplot(2, 2, i + 1)
    plt.imshow(img, cmap='gray')
    plt.title(title)
    plt.axis('off')

plt.tight_layout()
plt.savefig("output/task7_gaussian_blur_before_edge.png", dpi=150)
plt.show()
print("  → Gaussian blur smooths noise before differentiation")
print("  → Result: cleaner, less noisy edge maps\n")


# ═══════════════════════════════════════════════════════════════════
# TASK 8: Sobel X + Sobel Y = Complete Edge Map
# ═══════════════════════════════════════════════════════════════════
print("Task 8: Full edge map using Sobel X + Sobel Y")

sx = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
sy = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)

# Method 1: Magnitude (sqrt of sum of squares) — more accurate
magnitude = np.uint8(np.clip(np.sqrt(sx**2 + sy**2), 0, 255))

# Method 2: Weighted addition
combined = cv2.addWeighted(
    np.uint8(np.absolute(sx)), 0.5,
    np.uint8(np.absolute(sy)), 0.5,
    0
)

plt.figure(figsize=(14, 4))
plt.suptitle("Task 8: Complete Edge Map — Sobel X + Y", fontsize=14, fontweight='bold')

plt.subplot(1, 4, 1)
plt.imshow(img_gray, cmap='gray')
plt.title("Original")
plt.axis('off')

plt.subplot(1, 4, 2)
plt.imshow(np.uint8(np.absolute(sx)), cmap='gray')
plt.title("Sobel X")
plt.axis('off')

plt.subplot(1, 4, 3)
plt.imshow(np.uint8(np.absolute(sy)), cmap='gray')
plt.title("Sobel Y")
plt.axis('off')

plt.subplot(1, 4, 4)
plt.imshow(magnitude, cmap='gray')
plt.title("Combined (Magnitude)\nFull Edge Map")
plt.axis('off')

plt.tight_layout()
plt.savefig("output/task8_full_edge_map.png", dpi=150)
plt.show()
print("  → magnitude = sqrt(sobelX² + sobelY²) gives the true gradient magnitude\n")


# ═══════════════════════════════════════════════════════════════════
# TASK 9: Save all outputs using cv2.imwrite()
# ═══════════════════════════════════════════════════════════════════
print("Task 9: Saving all outputs with cv2.imwrite()")

final_sobelx   = np.uint8(np.absolute(cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)))
final_sobely   = np.uint8(np.absolute(cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)))
final_lap      = np.uint8(np.absolute(cv2.Laplacian(img_gray, cv2.CV_64F)))
final_sharp    = cv2.filter2D(img_gray, -1, sharp_kernel)
final_combined = np.uint8(np.clip(
    np.sqrt(cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)**2 +
            cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)**2), 0, 255))

outputs = {
    "output/sobel_x.jpg":      final_sobelx,
    "output/sobel_y.jpg":      final_sobely,
    "output/laplacian.jpg":    final_lap,
    "output/sharpened.jpg":    final_sharp,
    "output/edge_map_full.jpg": final_combined,
}

for path, image in outputs.items():
    success = cv2.imwrite(path, image)
    status = "✓ Saved" if success else "✗ Failed"
    print(f"  {status}: {path}")

print("\nAll tasks complete! Check the 'output/' folder for saved images.")