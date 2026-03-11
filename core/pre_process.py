import cv2
import numpy as np
from skimage.transform import radon

class PreProcessor:
    """
    Image preprocessing suite for SEM image preparation.
    Includes rotation, ROI extraction, auto-alignment (Radon), and contrast enhancement.
    """

    @staticmethod
    def rotate_image(image, angle):
        """
        Rotates the image by a specific angle around its center.

        Args:
            image (numpy.ndarray): Input image.
            angle (float): Rotation angle in degrees.

        Returns:
            numpy.ndarray: Rotated image.
        """
        if image is None: 
            return None
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR)

    @staticmethod
    def extract_roi(image, points):
        """
        Extracts a polygonal Region of Interest (ROI) from the image.

        Args:
            image (numpy.ndarray): Input image.
            points (list): List of (x, y) coordinates defining the ROI polygon.

        Returns:
            tuple: (roi_gray, mask_crop) where roi_gray is the cropped grayscale ROI 
                   and mask_crop is the binary mask.
        """
        if image is None or len(points) < 3:
            return None, None

        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        pts = np.array([points], np.int32)
        cv2.fillPoly(mask, pts, 255)

        # Calculate bounding box for the ROI
        x, y, w, h = cv2.boundingRect(pts)
        roi_crop = image[y:y+h, x:x+w].copy()
        mask_crop = mask[y:y+h, x:x+w]

        # Convert to grayscale if necessary
        if len(roi_crop.shape) == 3:
            roi_gray = cv2.cvtColor(roi_crop, cv2.COLOR_BGR2GRAY)
        else:
            roi_gray = roi_crop
            
        # Apply mask to isolate the ROI
        roi_gray = cv2.bitwise_and(roi_gray, roi_gray, mask=mask_crop)
        
        return roi_gray, mask_crop

    @staticmethod
    def auto_correct_radon(roi_gray):
        """
        Automatically aligns the vertical structures (lines/vias) in an ROI using 
        the Radon Transform to find the dominant structural orientation.

        Args:
            roi_gray (numpy.ndarray): Grayscale ROI image.

        Returns:
            tuple: (corrected_roi, best_angle) where best_angle is the calculated tilt.
        """
        h, w = roi_gray.shape
        # Downscale for performance if ROI is too large
        scale = 256 / max(h, w)
        if scale < 1.0:
            small_img = cv2.resize(roi_gray, None, fx=scale, fy=scale)
        else:
            small_img = roi_gray

        # Define search range for tilt correction (-20 to 20 degrees)
        theta = np.linspace(-20., 20., 180, endpoint=False)
        sinogram = radon(small_img, theta=theta, circle=False)
        
        # Dominant orientation corresponds to the maximum variance/RMS in the sinogram
        rms = np.std(sinogram, axis=0)
        best_angle = theta[np.argmax(rms)]
        
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, -best_angle, 1.0)
        corrected = cv2.warpAffine(roi_gray, M, (w, h), flags=cv2.INTER_LINEAR)
        
        return corrected, best_angle

    @staticmethod
    def enhance_contrast(roi_gray):
        """
        Enhances SEM image contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization).

        Args:
            roi_gray (numpy.ndarray): Grayscale ROI image.

        Returns:
            numpy.ndarray: Contrast-enhanced image.
        """
        # clipLimit controls enhancement intensity; tileGridSize defines local window size.
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        enhanced = clahe.apply(roi_gray)
        return enhanced