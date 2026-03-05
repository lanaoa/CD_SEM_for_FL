import cv2
import numpy as np
import os

class ImageLoader:
    @staticmethod
    def load(file_path):
        """
        读取图像，支持中文路径。
        :param file_path: 图像路径
        :return: OpenCV image (numpy array, BGR) or None
        """
        if not os.path.exists(file_path):
            return None
            
        try:
            # 使用 numpy 读取二进制流，再解码，完美解决中文路径问题
            raw_data = np.fromfile(file_path, dtype=np.uint8)
            img = cv2.imdecode(raw_data, cv2.IMREAD_COLOR)
            return img
        except Exception as e:
            print(f"Error loading image: {e}")
            return None