import sys
from pathlib import Path
from paddleocr import PaddleOCRVL
import json
from datetime import datetime

def process_file(input_file, output_dir=None):
    """
    Process PDF or image with PaddleOCRVL
    """
    input_path = Path(input_file)
    
    if not input_path.exists():
        print(f"Error: File not found: {input_file}")
        return False
    
    # Set output directory
    if output_dir is None:
        output_dir = input_path.parent / "ocr_output"
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Processing: {input_file}")
    print(f"Output directory: {output_dir}")
    
    # Initialize PaddleOCRVL with GPU
    print("Initializing PaddleOCRVL...")
    pipeline = PaddleOCRVL()
    print("✓ Pipeline initialized")
    
    # Run prediction
    print("Running OCR...")
    output = pipeline.predict(input=str(input_path))
    print(f"✓ Found {len(output)} page(s)")
    
    # Extract markdown and images
    markdown_list = []
    markdown_images = []
    
    for i, res in enumerate(output):
        md_info = res.markdown
        markdown_list.append(md_info)
        markdown_images.append(md_info.get("markdown_images", {}))
        print(f"  Page {i+1}: Processed")
    
    # Concatenate all markdown pages
    markdown_texts = pipeline.concatenate_markdown_pages(markdown_list)
    
    # Save markdown file
    mkd_file_path = output_dir / f"{input_path.stem}.md"
    with open(mkd_file_path, "w", encoding="utf-8") as f:
        f.write(markdown_texts)
    print(f"✓ Markdown saved to: {mkd_file_path}")
    
    # Save extracted images
    image_count = 0
    for item in markdown_images:
        if item:
            for path, image in item.items():
                file_path = output_dir / path
                file_path.parent.mkdir(parents=True, exist_ok=True)
                image.save(file_path)
                image_count += 1
    
    if image_count > 0:
        print(f"✓ Saved {image_count} extracted image(s)")
    
    # Save metadata
    metadata = {
        "source_file": str(input_path.absolute()),
        "processed_at": datetime.now().isoformat(),
        "pages": len(output),
        "images_extracted": image_count,
        "markdown_file": str(mkd_file_path),
        "output_directory": str(output_dir)
    }
    
    metadata_path = output_dir / f"{input_path.stem}_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Metadata saved to: {metadata_path}")
    
    return True

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python simple_ocr.py <input_file> [output_dir]")
        print("\nSupported formats: PDF, PNG, JPG, JPEG")
        print("\nExamples:")
        print("  python simple_ocr.py document.pdf")
        print("  python simple_ocr.py image.png results/")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None
    
    try:
        process_file(input_file, output_dir)
        print("\n✓ Processing complete!")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
