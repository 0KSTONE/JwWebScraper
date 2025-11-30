import cv2
import pytesseract
from PIL import Image

# Set the Tesseract path if necessary (Windows users)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Load the image
image_path = r"C:\Users\Miles\Documents\Bible_Project\ELDERS_BOOK_1991_Pay_attention_to_yourselves_and_to_all_the_flock_WITH_CONFIDENTIAL_NOTES_(ks91-E).pdf"
image = cv2.imread(image_path)

# Convert to grayscale for better accuracy
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Apply thresholding (useful for handwritten text)
gray = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]

# Perform OCR
text = pytesseract.image_to_string(gray, lang="eng")  # Add 'eng+spa' for multiple languages

with open("Input.txt", "w", encoding="utf-8", error="replace") as file:
    file.write(text)

print("OCR complete. Text saved to 'Input.txt'.")
