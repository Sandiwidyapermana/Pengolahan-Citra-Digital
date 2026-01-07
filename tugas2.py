import cv2
import matplotlib.pyplot as plt
import numpy as np


FILE_CITRA = 'Tugas2/Aku2.jpg' 


try:
    
    img_bgr = cv2.imread(FILE_CITRA)
    if img_bgr is None:
        raise FileNotFoundError(f"File citra '{FILE_CITRA}' tidak ditemukan.")

    
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    
    B, G, R = cv2.split(img_bgr) 

    print(f"Citra '{FILE_CITRA}' berhasil dibaca.")
    print(f"Dimensi Citra (Tinggi, Lebar, Kanal): {img_rgb.shape}")

except FileNotFoundError as e:
    print(f"ERROR: {e}")
    exit()


zeros = np.zeros_like(R)
red_channel = cv2.merge([zeros, zeros, R]) 


green_channel = cv2.merge([zeros, G, zeros])


blue_channel = cv2.merge([B, zeros, zeros])



gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)



threshold_manual = 128

_, binary_manual = cv2.threshold(gray, threshold_manual, 255, cv2.THRESH_BINARY)

otsu_threshold, binary_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print(f"Nilai Threshold Otsu Otomatis: {otsu_threshold:.2f}")

plt.figure(figsize=(12, 12))
plt.suptitle(f"Hasil Pengolahan Citra: {FILE_CITRA}", fontsize=16)


plt.subplot(3, 3, 1)
plt.imshow(img_rgb)
plt.title("1. Citra RGB (Gambar 2)")
plt.axis('off')


plt.subplot(3, 3, 2)
plt.imshow(cv2.cvtColor(red_channel, cv2.COLOR_BGR2RGB)) # Perlu konversi lagi
plt.title("2. Kanal Merah (Gambar 3)")
plt.axis('off')

plt.subplot(3, 3, 3)
plt.imshow(cv2.cvtColor(green_channel, cv2.COLOR_BGR2RGB))
plt.title("3. Kanal Hijau (Gambar 4)")
plt.axis('off')

plt.subplot(3, 3, 4)
plt.imshow(cv2.cvtColor(blue_channel, cv2.COLOR_BGR2RGB))
plt.title("4. Kanal Biru (Gambar 5)")
plt.axis('off')


plt.subplot(3, 3, 5)
plt.imshow(gray, cmap='gray')
plt.title("5. Citra Grayscale (Gambar 7)")
plt.axis('off')


plt.subplot(3, 3, 6)
plt.imshow(binary_manual, cmap='gray')
plt.title(f"6. Biner Manual (Th: {threshold_manual}) (Gambar 8)")
plt.axis('off')


plt.subplot(3, 3, 7)
plt.imshow(binary_otsu, cmap='gray')
plt.title(f"7. Biner Otsu (Th: {int(otsu_threshold)}) (Gambar 9)")
plt.axis('off')

plt.tight_layout(rect=[0, 0.03, 1, 0.95]) 
plt.show()