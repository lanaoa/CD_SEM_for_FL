from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

class HistogramCanvas(FigureCanvas):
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
        self.ax.set_title("Distribution Analysis")
        self.ax.grid(True, which="both", ls="-", alpha=0.3)
        self.ax.set_visible(False) # 没有数据时隐藏
        self.draw()

    def plot_distribution(self, data, data_type="CD"):
        """
        绘制数据分布直方图 + 高斯拟合
        :param data: 一维数值数组 (nm)
        :param data_type: "CD" or "Edge Deviation"
        """
        self.ax.clear()
        self.ax.set_visible(True)
        
        # 过滤无效值
        data = np.array(data)
        data = data[~np.isnan(data)]
        
        if len(data) == 0:
            self.draw()
            return

        # 统计参数
        mu, std = norm.fit(data)
        
        # 绘制直方图
        # density=True 归一化以便绘制拟合曲线
        n, bins, patches = self.ax.hist(data, bins=30, density=True, 
                                      color='#00AAFF', alpha=0.6, edgecolor='black', label='Data')
        
        # 绘制拟合曲线
        xmin, xmax = self.ax.get_xlim()
        x = np.linspace(xmin, xmax, 100)
        p = norm.pdf(x, mu, std)
        self.ax.plot(x, p, 'r--', linewidth=2, label=f'Fit ($\sigma$={std:.2f})')
        
        # 设置标题和标签
        if data_type == "CD":
            self.ax.set_title(f"Local CD Distribution (Mean={mu:.2f} nm)")
            self.ax.set_xlabel("CD Value (nm)")
        else:
            self.ax.set_title(f"Edge Deviation Distribution (3$\sigma$={3*std:.2f} nm)")
            self.ax.set_xlabel("Deviation from Line (nm)")
            
        self.ax.set_ylabel("Probability Density")
        self.ax.grid(True, alpha=0.3)
        self.ax.legend(fontsize='small')
        
        self.draw()