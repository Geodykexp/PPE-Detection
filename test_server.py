import os
import requests

url = "http://127.0.0.1:8000/predict"
image_path = "C:\\Users\\Ikenna George\\Backup\\Documents\\DATA SCIENCE & PROGRAMMING\\DATA SCIENCE PROJECTS\\PPE_Detection_Project\\Test_images\\Personal-Protective-EquipmentPPE-1536x1152.jpg"

try:
    with open(image_path, 'rb') as file:
        files = {'file': (os.path.basename(image_path), file, 'image/jpeg')}
        response = requests.post(url, files=files)
        response.raise_for_status()
        print(response.status_code)
        print(response.text)
except requests.exceptions.RequestException as e:
    print(f"Error during request: {e}")
    if e.response is not None:
        print(f"Response text: {e.response.text}")
except FileNotFoundError:
    print(f"Image file not found: {image_path}")
