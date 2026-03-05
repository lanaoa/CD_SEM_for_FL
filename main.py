import sys
from PyQt5.QtWidgets import QApplication
from gui.main_window import MainWindow

def main():
    # 1. 创建应用
    app = QApplication(sys.argv)
    
    # 2. 设置全局样式 (可选，简单的暗色主题)
    app.setStyle('Fusion')
    
    # 3. 创建并显示主窗口   
    window = MainWindow()
    window.show()
    
    # 4. 进入事件循环
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
