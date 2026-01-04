import requests
import mimetypes  # <--- 1. Add this import
from pathlib import Path
from typing import Optional

class PaddleOCRClient:
    """Simple client for PaddleOCRVL service"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip('/')

    # Helper to get correct mime type
    def _get_files_payload(self, file_path: Path, f):
        # Try to guess mime type
        mime_type, _ = mimetypes.guess_type(file_path)
        
        # Fallback if system can't guess (common in minimal envs)
        if not mime_type:
            ext = file_path.suffix.lower()
            if ext == '.pdf':
                mime_type = 'application/pdf'
            elif ext in ['.jpg', '.jpeg']:
                mime_type = 'image/jpeg'
            elif ext == '.png':
                mime_type = 'image/png'
            else:
                mime_type = 'application/octet-stream'
                
        # Return the 3-tuple: (filename, file_object, content_type)
        return {'file': (file_path.name, f, mime_type)}
    
    def health_check(self) -> dict:
        """Check if service is running"""
        response = requests.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()
    
    def ocr_markdown(self, file_path: str) -> str:
        """Fast OCR - returns only markdown text"""
        file_path = Path(file_path)
        
        with open(file_path, 'rb') as f:
            # Use the helper to ensure Content-Type is sent
            files = self._get_files_payload(file_path, f)
            response = requests.post(
                f"{self.base_url}/ocr/markdown",
                files=files
            )
            response.raise_for_status()
        
        data = response.json()
        return data['markdown']
    
    def ocr_full(self, file_path: str) -> dict:
        """Full OCR - returns markdown + images in JSON"""
        file_path = Path(file_path)
        
        with open(file_path, 'rb') as f:
            files = self._get_files_payload(file_path, f)
            response = requests.post(
                f"{self.base_url}/ocr",
                files=files
            )
            response.raise_for_status()
        
        return response.json()
    
    def ocr_download(self, file_path: str, output_path: Optional[str] = None) -> str:
        """Download OCR results as zip file"""
        file_path = Path(file_path)
        
        if output_path is None:
            output_path = f"{file_path.stem}_ocr.zip"
        
        with open(file_path, 'rb') as f:
            files = self._get_files_payload(file_path, f)
            response = requests.post(
                f"{self.base_url}/ocr/file",
                files=files
            )
            response.raise_for_status()
        
        with open(output_path, 'wb') as f:
            f.write(response.content)
        
        return output_path
    
    # ... (rest of the file remains the same) ...
    def save_markdown(self, file_path: str, output_path: Optional[str] = None) -> str:
        file_path = Path(file_path)
        if output_path is None:
            output_path = f"{file_path.stem}.md"
        markdown = self.ocr_markdown(file_path)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(markdown)
        return output_path

if __name__ == "__main__":
    import sys
    # Initialize client
    client = PaddleOCRClient("http://localhost:8000")
    
    # Check health
    try:
        health = client.health_check()
        print(f"✓ Service is {health['status']}")
    except Exception as e:
        print(f"✗ Service not available: {e}")
        sys.exit(1)
    
    if len(sys.argv) < 2:
        print("\nUsage: python client.py <file_path> [mode]")
        sys.exit(0)
    
    file_path = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "markdown"
    
    try:
        if mode == "markdown":
            print(f"Processing {file_path}...")
            markdown = client.ocr_markdown(file_path)
            output = client.save_markdown(file_path)
            print(f"✓ Saved to: {output}")
            
        elif mode == "full":
            print(f"Processing {file_path} (full mode)...")
            result = client.ocr_full(file_path)
            print(f"✓ Pages: {result['pages']}")
            print(f"✓ Images: {len(result['images'])}")
        
        elif mode == "download":
            print(f"Downloading results for {file_path}...")
            output = client.ocr_download(file_path)
            print(f"✓ Downloaded to: {output}")
        
        else:
            print(f"Unknown mode: {mode}")
            sys.exit(1)
    
    except requests.exceptions.RequestException as e:
        print(f"✗ Error: {e}")
        sys.exit(1)
