import numpy as np
from scipy import signal
from scipy.optimize import curve_fit

class RoughnessAnalyzer:
    @staticmethod
    def analyze(edge_map, pixel_size_nm=1.0):
        """
        计算单线的 LER 和 PSD
        """
        results = []
        height, num_lines = edge_map.shape
        fs = 1.0 / pixel_size_nm
        
        for i in range(num_lines):
            edge_data = edge_map[:, i]
            valid_mask = ~np.isnan(edge_data)
            if np.sum(valid_mask) < 10:
                results.append(None)
                continue
                
            clean_edge = edge_data[valid_mask]
            
            # Detrend (去趋势)
            residuals = signal.detrend(clean_edge, type='linear')
            
            # Biased LER (3 sigma)
            std_dev = np.std(residuals)
            ler_3sigma = 3 * std_dev * pixel_size_nm
            
            # PSD 计算
            freqs, psd = signal.periodogram(residuals * pixel_size_nm, fs=fs, scaling='density')
            
            # 剔除 DC 分量 (f=0)
            freqs = freqs[1:]
            psd = psd[1:]
            
            results.append({
                "ler": ler_3sigma,
                "freqs": freqs,
                "psd": psd
            })
            
        return results

    @staticmethod
    def compute_average_psd(results):
        """计算多条线的平均 PSD"""
        valid_res = [r for r in results if r is not None]
        if not valid_res: return None, None
        
        # 假设所有线的长度一致，频率轴相同
        # 如果长度不一致，这里需要插值，暂按一致处理
        min_len = min([len(r['psd']) for r in valid_res])
        
        psd_list = []
        for r in valid_res:
            psd_list.append(r['psd'][:min_len])
            
        psd_matrix = np.vstack(psd_list)
        avg_psd = np.mean(psd_matrix, axis=0)
        freqs = valid_res[0]['freqs'][:min_len]
        
        return freqs, avg_psd

    @staticmethod
    def fit_palasantzas(freqs, psd_values):
        """
        拟合 Palasantzas 模型并计算 Unbiased LER
        Model: PSD(f) = A / (1 + (B*f)^2)^C + D
        """
        # 定义对数域模型 (Log-Log拟合更稳定)
        def model_log(f, psd0, xi, alpha, noise):
            # A=psd0, B=2*pi*xi, C=0.5+alpha, D=noise
            term = (1 + (2 * np.pi * f * xi)**2)
            signal_part = psd0 / (term ** (0.5 + alpha))
            return np.log10(signal_part + noise)

        # 初始猜测 (Initial Guess)
        # Noise: 取高频部分的平均值
        noise_init = np.mean(psd_values[-int(len(psd_values)*0.2):])
        # PSD0: 取低频部分的平均值
        psd0_init = np.mean(psd_values[:5])
        
        p0 = [psd0_init, 10.0, 0.5, noise_init] # [psd0, xi, alpha, noise]
        # 限制范围: 全部 > 0, alpha 在 0~1.5 之间
        bounds = ([0, 0, 0, 0], [np.inf, np.inf, 1.5, np.inf])

        try:
            popt, _ = curve_fit(model_log, freqs, np.log10(psd_values), p0=p0, bounds=bounds, maxfev=5000)
            
            # 计算拟合曲线 (还原回线性尺度)
            fitted_curve = 10**model_log(freqs, *popt)
            
            params = {
                'psd0': popt[0],
                'xi': popt[1],
                'alpha': popt[2],
                'noise': popt[3]
            }
            
            # --- 计算 Unbiased LER ---
            # 方法: 积分 (PSD_measured - Noise_floor)
            psd_pure = psd_values - params['noise']
            psd_pure[psd_pure < 0] = 0 # 避免负值
            
            var_unbiased = np.trapz(psd_pure, freqs)
            ler_unbiased = 3 * np.sqrt(var_unbiased)
            
            return params, fitted_curve, ler_unbiased
            
        except Exception as e:
            print(f"Fitting failed: {e}")
            return None, None, None