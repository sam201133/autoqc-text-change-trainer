import zipfile
import os
import sys

zip_path = '/app/data/datasets.zip'
extract_path = '/app/data/'

if not os.path.exists(zip_path):
    print(f"Error: {zip_path} not found!")
    sys.exit(1)

print(f"Start extracting {zip_path} to {extract_path}...")
print("This may take a while for 40GB data...")

try:
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_path)
    print("Extraction complete!")
    
    # Verify processed folder exists
    if os.path.exists(os.path.join(extract_path, 'processed')):
        print("Verified: 'processed' folder exists.")
    else:
        print("Warning: 'processed' folder not found after extraction. Check zip structure.")
        
except Exception as e:
    print(f"Error extracting: {e}")
    sys.exit(1)
