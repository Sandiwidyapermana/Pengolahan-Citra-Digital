import cv2
import matplotlib.pyplot as plt
import numpy as np
import math

FILE_CITRA = 'Tugas6/Aku3.jpg'

try:
    img_bgr = cv2.imread(FILE_CITRA)
    if img_bgr is None:
        raise FileNotFoundError(f"File citra '{FILE_CITRA}' tidak ditemukan.")

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

except FileNotFoundError as e:
    print(f"ERROR: {e}")
    exit()

_, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

contours, hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

if not contours:
    print("Tidak ditemukan kontur objek pada citra.")
    exit()

largest_contour = max(contours, key=cv2.contourArea)

area = cv2.contourArea(largest_contour)
perimeter = cv2.arcLength(largest_contour, True)

x, y, w, h = cv2.boundingRect(largest_contour)
(cx, cy), radius = cv2.minEnclosingCircle(largest_contour)

if len(largest_contour) >= 5:
    ellipse = cv2.fitEllipse(largest_contour)
    (xc, yc), (d1, d2), angle = ellipse
    
    a = max(d1, d2) / 2
    b = min(d1, d2) / 2
    
    eccentricity = math.sqrt(1 - (b**2 / a**2))
else:
    eccentricity = 0.0
    a, b = 0, 0
    ellipse = None

if perimeter > 0:
    metric = (4 * math.pi * area) / (perimeter**2)
else:
    metric = 0.0

img_result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
cv2.drawContours(img_result, [largest_contour], -1, (0, 255, 0), 2)
if ellipse:
    cv2.ellipse(img_result, ellipse, (0, 0, 255), 2)

print(f"Hasil Ekstraksi Ciri untuk objek terbesar pada {FILE_CITRA}:")
print(f"Luas (Area): {area:.2f}")
print(f"Keliling (Perimeter): {perimeter:.2f}")
print(f"Eccentricity: {eccentricity:.4f}")
print(f"Metric: {metric:.4f}")

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(gray, cmap='gray')
plt.title("Citra Grayscale")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(cv2.cvtColor(img_result, cv2.COLOR_BGR2RGB))
plt.title("Kontur dan Ellipse")
plt.axis('off')

plt.tight_layout()
plt.show()