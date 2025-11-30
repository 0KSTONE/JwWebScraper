from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import time

def expand_dynatree(base_url):
    driver = webdriver.Chrome()  # or Firefox
    driver.get(base_url)

    # 1. Find all expanders (the tiny triangles/arrows) that reveal subfolders
    #    This selector might differ depending on your HTML
    expanders = driver.find_elements(By.CLASS_NAME, "dynatree-expander")

    # 2. Click each expander
    for expander in expanders:
        # Check if it's clickable/expandable
        if expander.is_displayed() and expander.is_enabled():
            expander.click()
            time.sleep(1)  # Let the tree load

    # 3. Now collect all anchor tags
    links = driver.find_elements(By.TAG_NAME, "a")
    pdf_urls = []
    for link in links:
        href = link.get_attribute("href")
        if href and href.lower().endswith(".pdf"):
            pdf_urls.append(href)

    print("Found PDFs:", pdf_urls)
    # Download the PDFs as needed (requests, wget, etc.)

    driver.quit()

expand_dynatree("https://www.watchtowerwayback.org/en/static1/library")  # Adjust as needed
