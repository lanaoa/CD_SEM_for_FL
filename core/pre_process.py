import cv2
import numpy as np
from skimage.transform import radon

class PreProcessor:
    @staticmethod
    def rotate_image(image, angle):
        if image is None: return None
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR)

    @staticmethod
    def extract_roi(image, points):
        if image is None or len(points) < 3:
            return None, None

        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        pts = np.array([points], np.int32)
        cv2.fillPoly(mask, pts, 255)

        x, y, w, h = cv2.boundingRect(pts)
        roi_crop = image[y:y+h, x:x+w].copy()
        mask_crop = mask[y:y+h, x:x+w]

        if len(roi_crop.shape) == 3:
            roi_gray = cv2.cvtColor(roi_crop, cv2.COLOR_BGR2GRAY)
        else:
            roi_gray = roi_crop
            
        roi_gray = cv2.bitwise_and(roi_gray, roi_gray, mask=mask_crop)
        
        return roi_gray, mask_crop

    @staticmethod
    def auto_correct_radon(roi_gray):
        h, w = roi_gray.shape
        scale = 256 / max(h, w)
        if scale < 1.0:
            small_img = cv2.resize(roi_gray, None, fx=scale, fy=scale)
        else:
            small_img = roi_gray

        theta = np.linspace(-20., 20., 180, endpoint=False)
        sinogram = radon(small_img, theta=theta, circle=False)
        
        rms = np.std(sinogram, axis=0)
        best_angle = theta[np.argmax(rms)]
        
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, -best_angle, 1.0)
        corrected = cv2.warpAffine(roi_gray, M, (w, h), flags=cv2.INTER_LINEAR)
        
        return corrected, best_angle

    # --- 【新增】对比度增强函数 ---
    @staticmethod
    def enhance_contrast(roi_gray):
        """
        使用 CLAHE (Contrast Limited Adaptive Histogram Equalization) 增强 SEM 图像
        """
        # clipLimit 控制对比度增强的程度，越高对比度越强，但噪声也会增加
        # tileGridSize 控制局部窗口大小
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        enhanced = clahe.apply(roi_gray)
        return enhanced