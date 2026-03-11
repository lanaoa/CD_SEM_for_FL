import cv2
import numpy as np
import os

class ImageLoader:
    """
    Utility class for robust image loading.
    """

    @staticmethod
    def load(file_path):
        """
        Loads an image from the specified path. 
        Supports Unicode file paths (e.g., Chinese characters) by using numpy buffer decoding.

        Args:
            file_path (str): The absolute or relative path to the image file.

        Returns:
            numpy.ndarray: The decoded image in BGR format, or None if loading fails.
        """
        if not os.path.exists(file_path):
            return None
            
        try:
            # Read file as raw byte stream to handle non-ASCII paths
            raw_data = np.fromfile(file_path, dtype=np.uint8)
            img = cv2.imdecode(raw_data, cv2.IMREAD_COLOR)
            return img
        except Exception as e:
            # Log error if decoding or reading fails
            print(f"Error loading image: {e}")
            return None