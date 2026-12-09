import hashlib
import json
import subprocess
from pathlib import Path

IMAGE_PATH = "netflix.jpg"

EXIFTOOL_PATH = r"C:\Users\MirzaAwaisRaza\AppData\Local\Programs\ExifTool\ExifTool.exe"

command = [
    EXIFTOOL_PATH,
    "-json",
    "-G1",
    "-a",
    "-s",
    IMAGE_PATH
]

result = subprocess.run(
    command,
    capture_output=True,
    text=True,
    check=True
)

metadata = json.loads(result.stdout)[0]

print("\n========== IMAGE METADATA ==========")

print("Image:", metadata.get("SourceFile"))
print("Width:", metadata.get("File:ImageWidth"))
print("Height:", metadata.get("File:ImageHeight"))

# Important metadata fields
important_fields = {
    "Camera Make": ["EXIF:Make", "IFD0:Make"],
    "Camera Model": ["EXIF:Model", "IFD0:Model"],
    "Original Date": ["EXIF:DateTimeOriginal"],
    "Creation Date": ["EXIF:CreateDate", "XMP:CreateDate"],
    "GPS Latitude": ["GPS:GPSLatitude"],
    "GPS Longitude": ["GPS:GPSLongitude"],
    "Editing Software": [
        "IFD0:Software",
        "EXIF:Software",
        "XMP:CreatorTool"
    ]
}

print("\n========== METADATA FIELD CHECK ==========")

for field_name, possible_keys in important_fields.items():

    value = None

    for key in possible_keys:
        if metadata.get(key):
            value = metadata[key]
            break

    if value is not None:
        print(f"{field_name}: Present ({value})")
    else:
        print(f"{field_name}: Not found")

print("\nMetadata analysis completed.")

# Calculate SHA-256 hash
sha256 = hashlib.sha256()

with open(IMAGE_PATH, "rb") as file:
    for chunk in iter(lambda: file.read(4096), b""):
        sha256.update(chunk)

print("\n========== FILE INTEGRITY ==========")
print("SHA-256:", sha256.hexdigest())

# Save or compare the original SHA-256 hash
integrity_file = Path("integrity.json")

if integrity_file.exists() and integrity_file.stat().st_size > 0:

    saved_data = json.loads(integrity_file.read_text(encoding="utf-8"))
    saved_hash = saved_data["sha256"]

    print("\n========== INTEGRITY COMPARISON ==========")

    if sha256.hexdigest() == saved_hash:
        print("Status: No changes detected since baseline was saved.")
    else:
        print("Status: File has changed since baseline was saved.")

else:

    integrity_data = {
        "image": IMAGE_PATH,
        "sha256": sha256.hexdigest()
    }

    integrity_file.write_text(
        json.dumps(integrity_data, indent=4),
        encoding="utf-8"
    )

    print("\nOriginal hash saved successfully.")
