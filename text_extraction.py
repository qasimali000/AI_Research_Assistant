import pymupdf
import requests
from bs4 import BeautifulSoup

def extract_text_from_pdf(file_path):
    doc = pymupdf.open(file_path)
    return "\n".join(page.get_text() for page in doc)

def extract_text_from_url(url):
    response = requests.get(url)
    soup = BeautifulSoup(response.content, 'html.parser')
    return ' '.join([p.get_text() for p in soup.find_all('p')])
