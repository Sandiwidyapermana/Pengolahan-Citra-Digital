import cv2
import matplotlib.pyplot as plt
import numpy as np

FILE_CITRA = 'Tugas7/Aku3.jpg'

try:
    img_bgr = cv2.imread(FILE_CITRA)
    if img_bgr is None:
        raise FileNotFoundError(f"File citra '{FILE_CITRA}' tidak ditemukan.")

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

except FileNotFoundError as e:
    print(f"ERROR: {e}")
    exit()

_, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

img_dilate = cv2.dilate(binary, kernel, iterations=1)

img_erode = cv2.erode(binary, kernel, iterations=1)

img_open = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

img_close = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

plt.figure(figsize=(12, 12))
plt.suptitle(f"Operasi Morfologi Citra: {FILE_CITRA}", fontsize=16)

plt.subplot(3, 2, 1)
plt.imshow(binary, cmap='gray')
plt.title("1. Citra Biner Asli")
plt.axis('off')

plt.subplot(3, 2, 2)
plt.imshow(img_dilate, cmap='gray')
plt.title("2. Dilasi (Dilatation)")
plt.axis('off')

plt.subplot(3, 2, 3)
plt.imshow(img_erode, cmap='gray')
plt.title("3. Erosi (Erosion)")
plt.axis('off')

plt.subplot(3, 2, 4)
plt.imshow(img_open, cmap='gray')
plt.title("4. Opening (Erode then Dilate)")
plt.axis('off')

plt.subplot(3, 2, 5)
plt.imshow(img_close, cmap='gray')
plt.title("5. Closing (Dilate then Erode)")
plt.axis('off')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()