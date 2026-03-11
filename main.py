import sys
from PyQt5.QtWidgets import QApplication
from gui.main_window import MainWindow

def main():
    """Entry point for the SEM Metrology application."""
    # Initialize the Qt application
    app = QApplication(sys.argv)
    
    # Set global application style (Fusion provides a clean cross-platform look)
    app.setStyle('Fusion')
    
    # Initialize and display the main application window
    window = MainWindow()
    window.show()
    
    # Execute the application event loop
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
