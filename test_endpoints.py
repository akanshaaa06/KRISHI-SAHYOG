import requests

url = "http://127.0.0.1:8000/farmer_help"
data = {"question": "Which crops should I grow in the Rabi season in Punjab?"}

try:
    response = requests.post(url, json=data, timeout=300)  # Increase timeout for Ollama
    if response.status_code == 200:
        print("Response from Krishi Sahyog AI:")
        print(response.json())
    else:
        print(f"Error {response.status_code}: {response.text}")
except requests.exceptions.RequestException as e:
    print("Request failed:", e)
