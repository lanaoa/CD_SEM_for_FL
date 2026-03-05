from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np

class PlotCanvas(FigureCanvas):
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        # 黑色背景主题
        plt.style.use('dark_background')
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.ax = self.fig.add_subplot(111)
        
        super().__init__(self.fig)
        self.setParent(parent)
        self.clear_plot()

    def clear_plot(self):
        self.ax.clear()
        self.ax.set_title("Roughness PSD Analysis")
        self.ax.set_xlabel("Frequency (nm$^{-1}$)")
        self.ax.set_ylabel("PSD (nm$^3$)")
        self.ax.grid(True, which="both", ls="-", alpha=0.3)
        self.draw()

    def plot_psd(self, results_pos, results_neg, avg_freqs=None, avg_psd=None, fit_curve=None, noise_level=None):
        """
        绘制 PSD 曲线 (Log-Log)
        :param avg_psd: 平均 PSD 数据
        :param fit_curve: 拟合模型数据
        :param noise_level: 拟合出的白噪声水平
        """
        self.ax.clear()
        
        # 1. 绘制所有单线的 PSD (半透明，作为背景)
        for res in results_pos:
            if res: self.ax.loglog(res['freqs'], res['psd'], color='red', alpha=0.15, lw=0.5)
        for res in results_neg:
            if res: self.ax.loglog(res['freqs'], res['psd'], color='cyan', alpha=0.15, lw=0.5)
            
        # 2. 绘制平均 PSD (白色实线)
        if avg_freqs is not None and avg_psd is not None:
            self.ax.loglog(avg_freqs, avg_psd, color='white', lw=1.5, label='Average PSD')
            
        # 3. 绘制拟合曲线 (黄色虚线)
        if fit_curve is not None:
            self.ax.loglog(avg_freqs, fit_curve, color='yellow', linestyle='--', lw=1.5, label='Fit Model')
            
        # 4. 绘制噪声基底 (灰色水平线)
        if noise_level is not None:
            self.ax.axhline(y=noise_level, color='gray', linestyle=':', label=f'Noise Floor: {noise_level:.2e}')

        # 设置坐标轴
        self.ax.set_title("LWR Power Spectral Density")
        self.ax.set_xlabel("Frequency f (nm$^{-1}$)")
        self.ax.set_ylabel("PSD (nm$^3$)")
        self.ax.grid(True, which="both", ls="-", alpha=0.3)
        self.ax.legend(fontsize='small', loc='lower left')
        
        self.draw()