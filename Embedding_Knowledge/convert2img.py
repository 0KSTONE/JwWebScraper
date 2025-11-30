from pdf2image import convert_from_path
import pytesseract
from PIL import Image

# Set path to Tesseract-OCR (needed for Windows)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

pdf_path = r"C:\Users\Miles\Documents\Bible_Project\ELDERS_BOOK_1991_Pay_attention_to_yourselves_and_to_all_the_flock_WITH_CONFIDENTIAL_NOTES_(ks91-E).pdf"  # Change this to your PDF file path

# Convert PDF to images (one image per page)
images = convert_from_path(pdf_path)

# Process each page
extracted_text = ""
for i, img in enumerate(images):
    text = pytesseract.image_to_string(img)  # Extract text from image
    extracted_text += f"\n\nPage {i+1}:\n{text}"

with open("Input.txt", "w", encoding="utf-8") as f:  # Save to text file
    f.write(extracted_text)
    

print("kill yourself")  # Print extracted text
