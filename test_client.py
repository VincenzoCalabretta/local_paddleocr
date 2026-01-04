import requests
from pathlib import Path

API_URL = "http://10.10.0.100:8000"

def test_health():
    r = requests.get(f"{API_URL}/health")
    print(f"Health check: {r.json()}")

def test_ocr(image_path: str):
    with open(image_path, 'rb') as f:
        files = {'file': (Path(image_path).name, f, 'image/jpeg')}
        r = requests.post(f"{API_URL}/ocr", files=files)
    
    if r.status_code == 200:
        data = r.json()
        print(f"\nOCR Results ({data['count']} text regions found):")
        for i, result in enumerate(data['results'], 1):
            print(f"{i}. {result['text']} (confidence: {result['confidence']:.2f})")
    else:
        print(f"Error: {r.status_code} - {r.text}")

if __name__ == "__main__":
    import sys
    test_health()
    if len(sys.argv) > 1:
        test_ocr(sys.argv[1])
    else:
        print("\nUsage: python test_client.py <image_path>")
