import cv2
import matplotlib.pyplot as plt
import numpy as np

FILE_CITRA = 'Tugas5/Aku3.jpg'

try:
    img_bgr = cv2.imread(FILE_CITRA)
    if img_bgr is None:
        raise FileNotFoundError(f"File citra '{FILE_CITRA}' tidak ditemukan.")

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

except FileNotFoundError as e:
    print(f"ERROR: {e}")
    exit()

# Sobel Deteksi Tepi (X dan Y)
sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

# Menggabungkan hasil Sobel X dan Y (Magnitudo Gradien)
sobel_combined = np.sqrt(sobelx**2 + sobely**2)
sobel_combined = cv2.normalize(sobel_combined, None, 0, 255, cv2.NORM_MINMAX)
sobel_combined = np.uint8(sobel_combined)

# Canny Deteksi Tepi (Thresholding rendah dan tinggi disetel)
canny = cv2.Canny(gray, 100, 200)

plt.figure(figsize=(10, 10))
plt.suptitle(f"Deteksi Tepi pada Citra: {FILE_CITRA}", fontsize=16)

# Citra Asli Grayscale
plt.subplot(2, 2, 1)
plt.imshow(gray, cmap='gray')
plt.title("Citra Asli (Grayscale)")
plt.axis('off')

# Sobel X
plt.subplot(2, 2, 2)
plt.imshow(np.abs(sobelx), cmap='gray')
plt.title("Sobel X")
plt.axis('off')

# Sobel Y
plt.subplot(2, 2, 3)
plt.imshow(np.abs(sobely), cmap='gray')
plt.title("Sobel Y")
plt.axis('off')

# Canny
plt.subplot(2, 2, 4)
plt.imshow(canny, cmap='gray')
plt.title("Canny (100, 200)")
plt.axis('off')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()