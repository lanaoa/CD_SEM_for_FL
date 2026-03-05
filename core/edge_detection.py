import numpy as np
from scipy.signal import find_peaks

class EdgeDetector:
    @staticmethod
    def measure(roi_image, target_lines=1, threshold_ratio=0.5, priors=None):
        """
        :param priors: list of float. 手动点击的位置。
        """
        profile = np.mean(roi_image, axis=0)
        gradient = np.gradient(profile)
        
        peaks_pos = []
        peaks_neg = []
        
        if priors and len(priors) > 0:
            for px in priors:
                px_int = int(px)
                if px_int < 0 or px_int >= len(gradient): continue
                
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
            p_pos, props_pos = find_peaks(gradient, prominence=0.1, distance=10)
            p_neg, props_neg = find_peaks(-gradient, prominence=0.1, distance=10)

            if len(p_pos) > target_lines:
                top_indices = np.argsort(props_pos['prominences'])[-target_lines:]
                p_pos = np.sort(p_pos[top_indices])
                
            if len(p_neg) > target_lines:
                top_indices = np.argsort(props_neg['prominences'])[-target_lines:]
                p_neg = np.sort(p_neg[top_indices])
                
            peaks_pos = p_pos
            peaks_neg = p_neg

        search_radius = 40 
        
        avg_edges_pos = []
        for p in peaks_pos:
            val = EdgeDetector._find_exact_edge(profile, p, threshold_ratio, search_radius)
            if not np.isnan(val): avg_edges_pos.append(val)
            
        avg_edges_neg = []
        for p in peaks_neg:
            val = EdgeDetector._find_exact_edge(profile, p, threshold_ratio, search_radius)
            if not np.isnan(val): avg_edges_neg.append(val)

        return profile, sorted(avg_edges_pos), sorted(avg_edges_neg)

    @staticmethod
    def measure_roughness(roi_image, guide_edges_pos, guide_edges_neg, absolute_threshold=None, threshold_ratio=0.5):
        """
        [新功能] 逐行检测边缘
        """
        h, w = roi_image.shape
        
        pos_map = np.full((h, len(guide_edges_pos)), np.nan)
        neg_map = np.full((h, len(guide_edges_neg)), np.nan)
        
        # 将局部搜索半径缩小到 15，防止在极其平缓的拖尾处到处乱飘找跨越点
        search_radius = 15 
        
        for y in range(h):
            row_profile = roi_image[y, :]
            
            def process_edge(guides, result_map):
                for i, guide_x in enumerate(guides):
                    if np.isnan(guide_x): continue
                    
                    result_map[y, i] = EdgeDetector._find_exact_edge(
                        row_profile, guide_x, 
                        threshold_ratio=threshold_ratio,
                        search_radius=search_radius,
                        absolute_threshold=absolute_threshold
                    )

            process_edge(guide_edges_pos, pos_map)
            process_edge(guide_edges_neg, neg_map)
                
        # --- 【核心新增】后处理：异常值剔除与插值 (Outlier Rejection & Interpolation) ---
        pos_map = EdgeDetector._clean_edge_map(pos_map)
        neg_map = EdgeDetector._clean_edge_map(neg_map)
        
        return pos_map, neg_map

    @staticmethod
    def _clean_edge_map(edge_map, max_sigma=3.0):
        """
        工业级去噪：使用 MAD (Median Absolute Deviation) 算法剔除跳变点，并进行线性插值
        """
        clean_map = edge_map.copy()
        
        for i in range(clean_map.shape[1]):
            col = clean_map[:, i]
            
            # 1. 过滤出有效数据
            valid_mask = ~np.isnan(col)
            if np.sum(valid_mask) < 10: 
                continue
                
            valid_data = col[valid_mask]
            
            # 2. 计算鲁棒统计量：中位数 和 MAD
            # 使用中位数而不是平均值，因为中位数完全不受极端跳变点的影响
            med = np.median(valid_data)
            mad = np.median(np.abs(valid_data - med))
            if mad == 0: mad = 1.0 # 防止除零
            
            # 工业标准：1.4826 * MAD 近似于正态分布的 1 Sigma
            sigma_approx = 1.4826 * mad
            
            # 定义上下边界 (超过 3 倍近似 Sigma 视为误识别噪点)
            # 对于 SEM 图像，如果 mad 太小，强制给一个 2.0 像素的基础容差，防止把正常的微小粗糙度当噪点过滤了
            tolerance = max(max_sigma * sigma_approx, 2.0) 
            upper_bound = med + tolerance
            lower_bound = med - tolerance
            
            # 3. 标记异常值为 NaN
            outlier_mask = (col > upper_bound) | (col < lower_bound)
            col[outlier_mask] = np.nan
            
            # 4. 对 NaN 区域（即跳变断掉的地方）进行线性插值缝合
            nan_mask = np.isnan(col)
            if np.any(nan_mask):
                x_valid = np.where(~nan_mask)[0] # 正常的 Y 坐标
                y_valid = col[~nan_mask]         # 正常的 X(边缘) 坐标
                x_interp = np.where(nan_mask)[0] # 异常跳变的 Y 坐标
                
                # 只有当存在有效点时才插值
                if len(x_valid) > 0:
                    col[nan_mask] = np.interp(x_interp, x_valid, y_valid)
            
            clean_map[:, i] = col
            
        return clean_map

    @staticmethod
    def _find_exact_edge(profile, approx_x, threshold_ratio=0.5, search_radius=40, absolute_threshold=None):
        L = len(profile)
        idx = int(approx_x)
        if np.isnan(approx_x) or idx < 0 or idx >= L: return np.nan
        
        start = max(0, idx - search_radius)
        end = min(L, idx + search_radius + 1)
        window_data = profile[start:end]
        
        if len(window_data) < 2: return np.nan
        
        if absolute_threshold is not None:
            target_val = absolute_threshold
        else:
            local_min = np.min(window_data)
            local_max = np.max(window_data)
            if local_max - local_min < 5: return np.nan 
            target_val = local_min + (local_max - local_min) * threshold_ratio
            
        diff = window_data - target_val
        crossings = np.where((diff[:-1] * diff[1:]) <= 0)[0]
        
        if len(crossings) == 0:
            return np.nan
            
        center_idx_in_window = idx - start
        best_c = crossings[np.argmin(np.abs(crossings - center_idx_in_window))]
        
        y1, y2 = window_data[best_c], window_data[best_c+1]
        x1, x2 = best_c + start, best_c + 1 + start
        
        if y2 == y1: 
            return float(x1)
            
        exact_x = x1 + (target_val - y1) * (x2 - x1) / (y2 - y1)
        
        return exact_x