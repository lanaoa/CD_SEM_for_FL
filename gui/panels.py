from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, 
                             QLabel, QSlider, QSpinBox, QDoubleSpinBox, QFormLayout, QTextEdit, QPushButton, QRadioButton, QButtonGroup)
from PyQt5.QtCore import Qt, pyqtSignal

class ControlPanel(QWidget):
    param_changed = pyqtSignal()
    export_clicked = pyqtSignal()
    assist_clicked = pyqtSignal()
    reset_clicked = pyqtSignal()
    redraw_roi_clicked = pyqtSignal()

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout()
        
        # --- Group 0: Project Controls ---
        grp_tools = QGroupBox("Project Controls")
        grp_tools.setStyleSheet("QGroupBox { font-weight: bold; color: white; }")
        tools_layout = QHBoxLayout()
        
        self.btn_reset = QPushButton("🔄 Reset All")
        self.btn_reset.setStyleSheet("""
            QPushButton { background-color: #CC0000; color: white; font-weight: bold; padding: 5px; border-radius: 4px; }
            QPushButton:hover { background-color: #FF4444; }
        """)
        self.btn_reset.clicked.connect(self.reset_clicked.emit)
        
        self.btn_redraw = QPushButton("✏️ Redraw ROI")
        self.btn_redraw.setStyleSheet("""
            QPushButton { background-color: #E67E22; color: white; font-weight: bold; padding: 5px; border-radius: 4px; }
            QPushButton:hover { background-color: #F39C12; }
        """)
        self.btn_redraw.clicked.connect(self.redraw_roi_clicked.emit)
        
        tools_layout.addWidget(self.btn_reset)
        tools_layout.addWidget(self.btn_redraw)
        grp_tools.setLayout(tools_layout)
        layout.addWidget(grp_tools)
        
        # --- Group 1: Mode Selection ---
        grp_mode = QGroupBox("Measurement Mode")
        grp_mode.setStyleSheet("QGroupBox { font-weight: bold; color: white; }")
        mode_layout = QVBoxLayout()
        
        self.rb_cd = QRadioButton("CD Only (Fast)")
        self.rb_ler = QRadioButton("LER Analysis (Detailed)")
        self.rb_cd.setChecked(True)
        self.rb_cd.setStyleSheet("color: white;")
        self.rb_ler.setStyleSheet("color: white;")
        
        self.btn_group = QButtonGroup()
        self.btn_group.addButton(self.rb_cd)
        self.btn_group.addButton(self.rb_ler)
        self.btn_group.buttonClicked.connect(self.emit_change)
        
        mode_layout.addWidget(self.rb_cd)
        mode_layout.addWidget(self.rb_ler)
        grp_mode.setLayout(mode_layout)
        layout.addWidget(grp_mode)

        # --- Group 2: Detection ---
        grp_detect = QGroupBox("Edge Detection")
        grp_detect.setStyleSheet("QGroupBox { font-weight: bold; color: white; }")
        form1 = QFormLayout()
        
        self.btn_assist = QPushButton("👆 Manual Assist")
        self.btn_assist.setCheckable(True)
        self.btn_assist.setStyleSheet("""
            QPushButton { background-color: #444; color: white; border: 1px solid gray; padding: 5px; }
            QPushButton:checked { background-color: #00AA00; border: 1px solid #00FF00; }
        """)
        self.btn_assist.clicked.connect(self.assist_clicked.emit)
        form1.addRow(self.btn_assist)
        
        self.spin_lines = QSpinBox()
        self.spin_lines.setRange(1, 10)
        self.spin_lines.setValue(1)
        self.spin_lines.valueChanged.connect(self.emit_change)
        form1.addRow("Target Lines:", self.spin_lines)
        
        self.slider_thresh = QSlider(Qt.Horizontal)
        self.slider_thresh.setRange(1, 99)
        self.slider_thresh.setValue(50)
        self.slider_thresh.valueChanged.connect(self.emit_change)
        form1.addRow("Threshold %:", self.slider_thresh)
        
        grp_detect.setLayout(form1)
        layout.addWidget(grp_detect)
        
        # --- Group 3: LER ---
        grp_ler = QGroupBox("LER Analysis")
        grp_ler.setStyleSheet("QGroupBox { font-weight: bold; color: white; }")
        form2 = QFormLayout()
        
        # --- [MODIFIED] Use QDoubleSpinBox for precise pixel size ---
        self.spin_pixel = QDoubleSpinBox()
        self.spin_pixel.setRange(0.0001, 10000.0) 
        self.spin_pixel.setDecimals(4) 
        self.spin_pixel.setValue(1.0) 
        self.spin_pixel.valueChanged.connect(self.emit_change) 
        form2.addRow("Pixel Size (nm):", self.spin_pixel)
        
        grp_ler.setLayout(form2)
        layout.addWidget(grp_ler)
        
        # --- Export ---
        self.btn_export = QPushButton("💾 Export Result (.csv)")
        self.btn_export.setStyleSheet("""
            QPushButton {
                background-color: #007ACC; color: white; font-weight: bold; padding: 8px; border-radius: 4px;
            }
            QPushButton:hover { background-color: #0099FF; }
        """)
        self.btn_export.clicked.connect(self.export_clicked.emit)
        layout.addWidget(self.btn_export)

        layout.addStretch() 
        
        # --- Log ---
        grp_log = QGroupBox("System Log")
        grp_log.setStyleSheet("QGroupBox { font-weight: bold; color: #00ff00; }")
        log_layout = QVBoxLayout()
        self.log_area = QTextEdit()
        self.log_area.setReadOnly(True)
        self.log_area.setStyleSheet("background-color: #101010; color: #00ff00; font-family: Consolas; font-size: 12px; border: 1px solid #333;")
        log_layout.addWidget(self.log_area)
        grp_log.setLayout(log_layout)
        layout.addWidget(grp_log, stretch=1)

        self.setLayout(layout)

    def emit_change(self):
        self.param_changed.emit()

    def log(self, message):
        self.log_area.append(f">> {message}")
        sb = self.log_area.verticalScrollBar()
        sb.setValue(sb.maximum())