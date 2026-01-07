import cv2
import matplotlib.pyplot as plt
import numpy as np


img = cv2.imread('Tugas1/Aku2.jpg')
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


rata_gray = np.mean(gray)
print("Derajat Keabuan (Rata-rata Intensitas):", rata_gray)


_, bw = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)


plt.figure(figsize=(10,5))

plt.subplot(1,4,1)
plt.imshow(img_rgb)
plt.title("RGB")
plt.axis("off")

plt.subplot(1,4,2)
plt.imshow(gray, cmap='gray')
plt.title("Grayscale")
plt.axis("off")

plt.subplot(1,4,3)
plt.imshow(bw, cmap='gray')
plt.title("Black & White")
plt.axis("off")

plt.subplot(1,4,4)
plt.hist(gray.ravel(), 256, [0,256])
plt.title("Histogram Gray")
plt.xlabel("Intensitas")
plt.ylabel("Jumlah Pixel")

plt.tight_layout()
plt.show()