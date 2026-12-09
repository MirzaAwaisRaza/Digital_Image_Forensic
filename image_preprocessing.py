
from pathlib import Path
from PIL import Image
import cv2

IMAGE_PATH = Path("netflix.jpg")

def validate_image(image_path):

    if not image_path.exists():
        print("Error: Image file not found.")
        return

    print("\n========== IMAGE VALIDATION ==========")

    # Check file size
    file_size = image_path.stat().st_size
    print(f"File size: {file_size / (1024 * 1024):.2f} MB")

    # Check image format and dimensions
    try:
        with Image.open(image_path) as image:
            image_format = image.format
            width, height = image.size
            image_mode = image.mode
            image.verify()

        print("Image format:", image_format)
        print("Width:", width)
        print("Height:", height)
        print("Color mode:", image_mode)

    except Exception as error:
        print("Invalid or unreadable image:", error)
        return

    # Check whether OpenCV can load the image
    image = cv2.imread(str(image_path))

    if image is None:
        print("OpenCV could not load the image.")
        return

    print("OpenCV loading: Successful")
    print("Image validation: Passed")


validate_image(IMAGE_PATH)


def resize_image(image_path, output_path, max_dimension=1024):

    image = cv2.imread(str(image_path))

    if image is None:
        print("Error: Cannot load image.")
        return

    height, width = image.shape[:2]

    scale = min(max_dimension / width, max_dimension / height, 1)

    new_width = int(width * scale)
    new_height = int(height * scale)

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    cv2.imwrite(str(output_path), resized)

    print("\n========== IMAGE RESIZING ==========")
    print("Original dimensions:", width, "x", height)
    print("Resized dimensions:", new_width, "x", new_height)
    print("Saved to:", output_path)


resize_image(
    IMAGE_PATH,
    Path("netflix_resized.jpg")
)
