import numpy as np
from scipy import signal
from scipy.optimize import curve_fit

class RoughnessAnalyzer:
    """
    Advanced analyzer for edge roughness metrics, including LER (Line Edge Roughness),
    PSD (Power Spectral Density), and model fitting for unbiased metrology.
    """

    @staticmethod
    def analyze(edge_map, pixel_size_nm=1.0):
        """
        Calculates LER and PSD for individual edges in an edge map.

        Args:
            edge_map (numpy.ndarray): 2D array of edge coordinates (height x num_edges).
            pixel_size_nm (float): Physical size of a single pixel in nanometers.

        Returns:
            list: List of dictionaries containing 'ler' (3-sigma), 'freqs', and 'psd' for each edge.
        """
        results = []
        height, num_lines = edge_map.shape
        fs = 1.0 / pixel_size_nm # Sampling frequency in nm^-1
        
        for i in range(num_lines):
            edge_data = edge_map[:, i]
            valid_mask = ~np.isnan(edge_data)
            if np.sum(valid_mask) < 10:
                results.append(None)
                continue
                
            clean_edge = edge_data[valid_mask]
            
            # Linear detrending to remove global tilt/drift before frequency analysis
            residuals = signal.detrend(clean_edge, type='linear')
            
            # Biased LER (3-sigma) calculation
            std_dev = np.std(residuals)
            ler_3sigma = 3 * std_dev * pixel_size_nm
            
            # Compute Power Spectral Density (PSD) using periodogram
            freqs, psd = signal.periodogram(residuals * pixel_size_nm, fs=fs, scaling='density')
            
            # Exclude DC component (f=0) to focus on stochastic roughness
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
        """
        Computes the ensemble average PSD across multiple detected edges.

        Args:
            results (list): Output from analyze() method.

        Returns:
            tuple: (freqs, avg_psd)
        """
        valid_res = [r for r in results if r is not None]
        if not valid_res: 
            return None, None
        
        # Determine minimum common length for alignment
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
        Fits the Power Spectral Density to the Palasantzas model to extract 
        stochastic parameters and calculate Unbiased LER.

        Model: PSD(f) = PSD0 / (1 + (2*pi*f*xi)^2)^(0.5 + alpha) + Noise_Floor

        Args:
            freqs (numpy.ndarray): Frequency axis (nm^-1).
            psd_values (numpy.ndarray): PSD values (nm^3).

        Returns:
            tuple: (params, fitted_curve, ler_unbiased)
        """
        # Define the model in log-log space for numerical stability during fitting
        def model_log(f, psd0, xi, alpha, noise):
            # psd0: Low-frequency plateau
            # xi: Correlation length
            # alpha: Hurst exponent (roughness exponent)
            # noise: SEM noise floor (white noise)
            term = (1 + (2 * np.pi * f * xi)**2)
            signal_part = psd0 / (term ** (0.5 + alpha))
            return np.log10(signal_part + noise)

        # Heuristic initial guesses for fitting parameters
        # Noise floor: Average of the highest 20% frequencies
        noise_init = np.mean(psd_values[-int(len(psd_values)*0.2):])
        # Low-frequency plateau: Average of the first 5 components
        psd0_init = np.mean(psd_values[:5])
        
        p0 = [psd0_init, 10.0, 0.5, noise_init] # [psd0, xi, alpha, noise]
        # Constraints: parameters must be positive; alpha typically < 1.5
        bounds = ([0, 0, 0, 0], [np.inf, np.inf, 1.5, np.inf])

        try:
            popt, _ = curve_fit(model_log, freqs, np.log10(psd_values), p0=p0, bounds=bounds, maxfev=5000)
            
            # Reconstruct the fitted curve in linear space
            fitted_curve = 10**model_log(freqs, *popt)
            
            params = {
                'psd0': popt[0],
                'xi': popt[1],
                'alpha': popt[2],
                'noise': popt[3]
            }
            
            # --- Unbiased LER Calculation ---
            # Integration of the signal PSD after noise floor subtraction
            psd_pure = psd_values - params['noise']
            psd_pure[psd_pure < 0] = 0 # Clamp negative results caused by noise
            
            var_unbiased = np.trapz(psd_pure, freqs)
            ler_unbiased = 3 * np.sqrt(var_unbiased)
            
            return params, fitted_curve, ler_unbiased
            
        except Exception as e:
            print(f"Palasantzas model fitting failed: {e}")
            return None, None, None