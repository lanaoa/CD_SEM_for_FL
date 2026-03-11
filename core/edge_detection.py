import numpy as np
from scipy.signal import find_peaks

class EdgeDetector:
    """
    Core engine for edge detection and metrology analysis in SEM images.
    Provides methods for CD (Critical Dimension) measurement and roughness calculation.
    """

    @staticmethod
    def measure(roi_image, target_lines=1, threshold_ratio=0.5, priors=None):
        """
        Detects primary edges in a Region of Interest (ROI) based on intensity profiles.

        Args:
            roi_image (numpy.ndarray): The cropped ROI image.
            target_lines (int): Number of target line structures to detect.
            threshold_ratio (float): The relative intensity threshold (0.0 to 1.0) for edge localization.
            priors (list, optional): List of manual seed points (x-coordinates) for edge searching.

        Returns:
            tuple: (profile, sorted_positive_edges, sorted_negative_edges)
        """
        # Calculate average intensity profile across rows
        profile = np.mean(roi_image, axis=0)
        gradient = np.gradient(profile)
        
        peaks_pos = []
        peaks_neg = []
        
        # Use prior seed points if provided (manual guidance)
        if priors and len(priors) > 0:
            for px in priors:
                px_int = int(px)
                if px_int < 0 or px_int >= len(gradient): 
                    continue
                
                # Sample local gradient to determine edge polarity
                s = max(0, px_int - 5)
                e = min(len(gradient), px_int + 5)
                local_grad = np.mean(gradient[s:e])
                
                if local_grad > 0:
                    peaks_pos.append(px)
                else:
                    peaks_neg.append(px)
                    
            peaks_pos = np.unique(peaks_pos)
            peaks_neg = np.unique(peaks_neg)
            
        else:
            # Automated peak detection using scipy
            p_pos, props_pos = find_peaks(gradient, prominence=0.1, distance=10)
            p_neg, props_neg = find_peaks(-gradient, prominence=0.1, distance=10)

            # Filter for top N peaks based on prominence
            if len(p_pos) > target_lines:
                top_indices = np.argsort(props_pos['prominences'])[-target_lines:]
                p_pos = np.sort(p_pos[top_indices])
                
            if len(p_neg) > target_lines:
                top_indices = np.argsort(props_neg['prominences'])[-target_lines:]
                p_neg = np.sort(p_neg[top_indices])
                
            peaks_pos = p_pos
            peaks_neg = p_neg

        # Local search radius for sub-pixel edge refinement
        search_radius = 40 
        
        avg_edges_pos = []
        for p in peaks_pos:
            val = EdgeDetector._find_exact_edge(profile, p, threshold_ratio, search_radius)
            if not np.isnan(val): 
                avg_edges_pos.append(val)
            
        avg_edges_neg = []
        for p in peaks_neg:
            val = EdgeDetector._find_exact_edge(profile, p, threshold_ratio, search_radius)
            if not np.isnan(val): 
                avg_edges_neg.append(val)

        return profile, sorted(avg_edges_pos), sorted(avg_edges_neg)

    @staticmethod
    def measure_roughness(roi_image, guide_edges_pos, guide_edges_neg, absolute_threshold=None, threshold_ratio=0.5):
        """
        Performs row-by-row edge detection to calculate roughness metrics (LER/LWR).

        Args:
            roi_image (numpy.ndarray): The input ROI image.
            guide_edges_pos (list): Reference x-coordinates for positive-polarity edges.
            guide_edges_neg (list): Reference x-coordinates for negative-polarity edges.
            absolute_threshold (float, optional): Fixed intensity threshold for edge detection.
            threshold_ratio (float): Relative threshold ratio if absolute_threshold is None.

        Returns:
            tuple: (pos_map, neg_map) containing detected edge coordinates for every row.
        """
        h, w = roi_image.shape
        
        pos_map = np.full((h, len(guide_edges_pos)), np.nan)
        neg_map = np.full((h, len(guide_edges_neg)), np.nan)
        
        # Reduced search radius to prevent drifting in shallow intensity slopes
        search_radius = 15 
        
        for y in range(h):
            row_profile = roi_image[y, :]
            
            def process_edge(guides, result_map):
                for i, guide_x in enumerate(guides):
                    if np.isnan(guide_x): 
                        continue
                    
                    result_map[y, i] = EdgeDetector._find_exact_edge(
                        row_profile, guide_x, 
                        threshold_ratio=threshold_ratio,
                        search_radius=search_radius,
                        absolute_threshold=absolute_threshold
                    )

            process_edge(guide_edges_pos, pos_map)
            process_edge(guide_edges_neg, neg_map)
                
        # Post-processing: Outlier rejection and linear interpolation
        pos_map = EdgeDetector._clean_edge_map(pos_map)
        neg_map = EdgeDetector._clean_edge_map(neg_map)
        
        return pos_map, neg_map

    @staticmethod
    def _clean_edge_map(edge_map, max_sigma=3.0):
        """
        Cleans edge maps by removing outliers and interpolating missing data points.
        Uses Median Absolute Deviation (MAD) for robust outlier detection.

        Args:
            edge_map (numpy.ndarray): 2D array of detected edge coordinates.
            max_sigma (float): Threshold for outlier rejection in terms of sigma approximation.

        Returns:
            numpy.ndarray: Cleaned edge map.
        """
        clean_map = edge_map.copy()
        
        for i in range(clean_map.shape[1]):
            col = clean_map[:, i]
            
            valid_mask = ~np.isnan(col)
            if np.sum(valid_mask) < 10: 
                continue
                
            valid_data = col[valid_mask]
            
            # Robust statistics: Median and MAD are resilient to extreme outliers
            med = np.median(valid_data)
            mad = np.median(np.abs(valid_data - med))
            if mad == 0: 
                mad = 1.0 # Prevent division by zero
            
            # Sigma approximation (1.4826 * MAD ≈ 1 Sigma for normal distribution)
            sigma_approx = 1.4826 * mad
            
            # Define rejection bounds. A minimum tolerance of 2.0 pixels is enforced
            # to preserve natural roughness in high-quality images.
            tolerance = max(max_sigma * sigma_approx, 2.0) 
            upper_bound = med + tolerance
            lower_bound = med - tolerance
            
            # Filter outliers
            outlier_mask = (col > upper_bound) | (col < lower_bound)
            col[outlier_mask] = np.nan
            
            # Linear interpolation for missing/rejected segments
            nan_mask = np.isnan(col)
            if np.any(nan_mask):
                x_valid = np.where(~nan_mask)[0]
                y_valid = col[~nan_mask]
                x_interp = np.where(nan_mask)[0]
                
                if len(x_valid) > 0:
                    col[nan_mask] = np.interp(x_interp, x_valid, y_valid)
            
            clean_map[:, i] = col
            
        return clean_map

    @staticmethod
    def _find_exact_edge(profile, approx_x, threshold_ratio=0.5, search_radius=40, absolute_threshold=None):
        """
        Refines edge localization using linear interpolation between pixels.

        Args:
            profile (numpy.ndarray): Intensity profile array.
            approx_x (float): Initial estimate of the edge position.
            threshold_ratio (float): Relative threshold (0.0 to 1.0).
            search_radius (int): Window size for local search.
            absolute_threshold (float, optional): Override relative threshold with a fixed value.

        Returns:
            float: Refined sub-pixel edge coordinate, or np.nan if detection fails.
        """
        L = len(profile)
        idx = int(approx_x)
        if np.isnan(approx_x) or idx < 0 or idx >= L: 
            return np.nan
        
        start = max(0, idx - search_radius)
        end = min(L, idx + search_radius + 1)
        window_data = profile[start:end]
        
        if len(window_data) < 2: 
            return np.nan
        
        # Determine intensity threshold level
        if absolute_threshold is not None:
            target_val = absolute_threshold
        else:
            local_min = np.min(window_data)
            local_max = np.max(window_data)
            if local_max - local_min < 5: 
                return np.nan # Low contrast rejection
            target_val = local_min + (local_max - local_min) * threshold_ratio
            
        # Detect zero-crossings of (intensity - threshold)
        diff = window_data - target_val
        crossings = np.where((diff[:-1] * diff[1:]) <= 0)[0]
        
        if len(crossings) == 0:
            return np.nan
            
        # Select the crossing closest to the initial estimate
        center_idx_in_window = idx - start
        best_c = crossings[np.argmin(np.abs(crossings - center_idx_in_window))]
        
        # Linear interpolation for sub-pixel accuracy
        y1, y2 = window_data[best_c], window_data[best_c+1]
        x1, x2 = best_c + start, best_c + 1 + start
        
        if y2 == y1: 
            return float(x1)
            
        exact_x = x1 + (target_val - y1) * (x2 - x1) / (y2 - y1)
        
        return exact_x