import cv2

img = cv2.imread("inputs/circuit1.jpg")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

enhanced = clahe.apply(gray)

cv2.imwrite("inputs/enhanced.jpg", enhanced)

print("Preprocessing completed")
