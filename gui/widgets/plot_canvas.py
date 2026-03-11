from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np

class PlotCanvas(FigureCanvas):
    """
    Matplotlib canvas for rendering Power Spectral Density (PSD) analysis results.
    Specialized for log-log plotting of LWR (Line Width Roughness) or LER.
    """
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        # Maintain dark theme for consistent scientific application feel
        plt.style.use('dark_background')
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.ax = self.fig.add_subplot(111)
        
        super().__init__(self.fig)
        self.setParent(parent)
        self.clear_plot()

    def clear_plot(self):
        """Clears the plot axes and resets labels."""
        self.ax.clear()
        self.ax.set_title("Roughness PSD Analysis")
        self.ax.set_xlabel("Frequency (nm$^{-1}$)")
        self.ax.set_ylabel("PSD (nm$^3$)")
        self.ax.grid(True, which="both", ls="-", alpha=0.3)
        self.draw()

    def plot_psd(self, results_pos, results_neg, avg_freqs=None, avg_psd=None, fit_curve=None, noise_level=None):
        """
        Renders PSD curves on a log-log scale.

        Args:
            results_pos (list): Individual edge PSD results for positive edges.
            results_neg (list): Individual edge PSD results for negative edges.
            avg_freqs (numpy.ndarray): Average frequency axis.
            avg_psd (numpy.ndarray): Ensemble average PSD values.
            fit_curve (numpy.ndarray): Values from the fitted Palasantzas model.
            noise_level (float): The SEM noise floor calculated during fitting.
        """
        self.ax.clear()
        
        # 1. Plot individual edge spectra as semi-transparent background curves
        for res in results_pos:
            if res: 
                self.ax.loglog(res['freqs'], res['psd'], color='red', alpha=0.15, lw=0.5)
        for res in results_neg:
            if res: 
                self.ax.loglog(res['freqs'], res['psd'], color='cyan', alpha=0.15, lw=0.5)
            
        # 2. Plot the ensemble average PSD (highlighted white line)
        if avg_freqs is not None and avg_psd is not None:
            self.ax.loglog(avg_freqs, avg_psd, color='white', lw=1.5, label='Average PSD')
            
        # 3. Plot the analytical fit model (dashed yellow line)
        if fit_curve is not None:
            self.ax.loglog(avg_freqs, fit_curve, color='yellow', linestyle='--', lw=1.5, label='Fit Model')
            
        # 4. Indicate the SEM noise floor
        if noise_level is not None:
            self.ax.axhline(y=noise_level, color='gray', linestyle=':', label=f'Noise Floor: {noise_level:.2e}')

        # Finalize chart decoration
        self.ax.set_title("Roughness Power Spectral Density")
        self.ax.set_xlabel("Frequency f (nm$^{-1}$)")
        self.ax.set_ylabel("PSD (nm$^3$)")
        self.ax.grid(True, which="both", ls="-", alpha=0.3)
        self.ax.legend(fontsize='small', loc='lower left')
        
        self.draw()