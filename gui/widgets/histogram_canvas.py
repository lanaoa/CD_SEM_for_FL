from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

class HistogramCanvas(FigureCanvas):
    """
    Matplotlib canvas for rendering statistical distributions of metrology data.
    Supports histogram plotting with Gaussian (Normal) distribution fitting.
    """
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        # Apply dark theme for consistent SEM software aesthetic
        plt.style.use('dark_background')
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.ax = self.fig.add_subplot(111)
        
        super().__init__(self.fig)
        self.setParent(parent)
        self.clear_plot()

    def clear_plot(self):
        """Resets the canvas and hides the axes if no data is present."""
        self.ax.clear()
        self.ax.set_title("Distribution Analysis")
        self.ax.grid(True, which="both", ls="-", alpha=0.3)
        self.ax.set_visible(False)
        self.draw()

    def plot_distribution(self, data, data_type="CD"):
        """
        Plots a histogram and fits a Gaussian distribution to the input data.

        Args:
            data (list|numpy.ndarray): 1D array of measurement values in nanometers.
            data_type (str): Type of data being plotted ("CD" or "Deviation").
        """
        self.ax.clear()
        self.ax.set_visible(True)
        
        # Filter out NaN values from failed detections
        data = np.array(data)
        data = data[~np.isnan(data)]
        
        if len(data) == 0:
            self.draw()
            return

        # Perform Gaussian distribution fitting
        mu, std = norm.fit(data)
        
        # Render normalized histogram
        n, bins, patches = self.ax.hist(data, bins=30, density=True, 
                                      color='#00AAFF', alpha=0.6, edgecolor='black', label='Data')
        
        # Superimpose the fitted Probability Density Function (PDF)
        xmin, xmax = self.ax.get_xlim()
        x = np.linspace(xmin, xmax, 100)
        p = norm.pdf(x, mu, std)
        self.ax.plot(x, p, 'r--', linewidth=2, label=f'Gaussian Fit ($\sigma$={std:.2f})')
        
        # Configure axis labels and titles based on metrology context
        if data_type == "CD":
            self.ax.set_title(f"Local CD Distribution (Mean={mu:.2f} nm)")
            self.ax.set_xlabel("CD Value (nm)")
        else:
            self.ax.set_title(f"Edge Deviation Distribution (3$\sigma$={3*std:.2f} nm)")
            self.ax.set_xlabel("Deviation from Mean Edge (nm)")
            
        self.ax.set_ylabel("Probability Density")
        self.ax.grid(True, alpha=0.3)
        self.ax.legend(fontsize='small')
        
        self.draw()