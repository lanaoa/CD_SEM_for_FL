import cv2
from PyQt5.QtWidgets import (QMainWindow, QAction, QFileDialog, QSplitter, QLabel, QStatusBar, QToolBar, QMessageBox, QTabWidget, QInputDialog)
from PyQt5.QtCore import Qt
import numpy as np
import os
from scipy import signal 

from gui.panels import ControlPanel
from gui.widgets.image_canvas import ImageCanvas
from gui.widgets.plot_canvas import PlotCanvas
from gui.widgets.histogram_canvas import HistogramCanvas
from core.image_loader import ImageLoader
from core.pre_process import PreProcessor
from core.edge_detection import EdgeDetector
from core.roughness import RoughnessAnalyzer
from utils.exporter import Exporter 

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SMILE-Python: CD & LER Metrology")
        self.resize(1200, 900)
        
        self.raw_image = None
        self.display_image = None
        self.current_roi = None    
        self.roi_coords = None
        self.current_angle = 0.0
        
        self.current_data_packet = None
        self.current_filename = "Unknown"
        self.manual_guide_x = [] 
        
        self.init_ui()
        self.control_panel.log("Welcome. Step 1: Load Image.")
        
    def init_ui(self):
        menubar = self.menuBar()
        file_menu = menubar.addMenu('File')
        load_action = QAction('Load Image', self)
        load_action.setShortcut('Ctrl+O')
        load_action.triggered.connect(self.load_image)
        file_menu.addAction(load_action)
        export_action = QAction('Export Data', self)
        export_action.setShortcut('Ctrl+S')
        export_action.triggered.connect(self.export_results)
        file_menu.addAction(export_action)
        
        toolbar = QToolBar("Main Toolbar")
        self.addToolBar(toolbar)
        
        # --- [NEW] Set Scale Button ---
        self.scale_action = QAction("📏 Set Scale", self)
        self.scale_action.triggered.connect(self.start_scale_mode)
        self.scale_action.setEnabled(False)
        toolbar.addAction(self.scale_action)

        self.rotate_action = QAction("1. Pre-Rotate", self)
        self.rotate_action.triggered.connect(self.start_rotate_mode)
        self.rotate_action.setEnabled(False)
        toolbar.addAction(self.rotate_action)
        
        self.roi_action = QAction("2. Draw ROI", self)
        self.roi_action.triggered.connect(self.start_roi_selection)
        self.roi_action.setEnabled(False)
        toolbar.addAction(self.roi_action)
        
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        
        main_splitter = QSplitter(Qt.Horizontal)
        self.setCentralWidget(main_splitter)
        
        self.image_canvas = ImageCanvas()
        self.image_canvas.roi_finished.connect(self.on_roi_finished) 
        self.image_canvas.rotation_finished.connect(self.on_manual_rotate_finished)
        self.image_canvas.guide_points_changed.connect(self.on_guide_points_changed)
        self.image_canvas.scale_measured.connect(self.on_scale_measured) # Connect Scale event
        main_splitter.addWidget(self.image_canvas)
        
        right_container = QSplitter(Qt.Vertical)
        self.control_panel = ControlPanel()
        self.control_panel.param_changed.connect(self.run_measurement)
        self.control_panel.export_clicked.connect(self.export_results)
        self.control_panel.assist_clicked.connect(self.toggle_assist_mode)
        self.control_panel.reset_clicked.connect(self.full_reset)
        self.control_panel.redraw_roi_clicked.connect(self.reset_roi_only)
        right_container.addWidget(self.control_panel)
        
        self.tabs = QTabWidget()
        self.tabs.setStyleSheet("QTabWidget::pane { border: 0; }")
        
        self.plot_canvas = PlotCanvas()
        self.hist_canvas = HistogramCanvas()
        
        self.tabs.addTab(self.plot_canvas, "📊 PSD Spectrum")
        self.tabs.addTab(self.hist_canvas, "📈 Distribution")
        
        right_container.addWidget(self.tabs)
        
        main_splitter.addWidget(right_container)
        main_splitter.setStretchFactor(0, 2)

    def full_reset(self):
        self.raw_image = None
        self.display_image = None
        self.current_roi = None
        self.roi_coords = None
        self.current_angle = 0.0
        self.current_data_packet = None
        self.current_filename = "Unknown"
        self.manual_guide_x = []
        self.image_canvas.reset_canvas()
        self.plot_canvas.clear_plot()
        self.hist_canvas.clear_plot()
        self.roi_action.setEnabled(False)
        self.rotate_action.setEnabled(False)
        self.scale_action.setEnabled(False) # Reset scale button
        if self.control_panel.btn_assist.isChecked():
            self.control_panel.btn_assist.setChecked(False)
        self.control_panel.log("-" * 20)
        self.control_panel.log("System Reset.")

    def reset_roi_only(self):
        if self.display_image is None: return
        self.current_roi = None
        self.roi_coords = None
        self.current_data_packet = None
        self.manual_guide_x = []
        self.plot_canvas.clear_plot()
        self.hist_canvas.clear_plot()
        self.image_canvas.clear_manual_guides()
        self.image_canvas.draw_result_lines(None, None)
        self.image_canvas.update_image(self.display_image)
        self.start_roi_selection()
        self.control_panel.log("-" * 20)
        self.control_panel.log("ROI Reset.")

    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Open Image", "", "Images (*.png *.jpg *.tif *.bmp)")
        if file_path:
            self.full_reset()
            img = ImageLoader.load(file_path)
            if img is not None:
                self.raw_image = img
                self.display_image = img.copy()
                self.current_filename = os.path.basename(file_path) 
                self.image_canvas.update_image(self.display_image)
                self.roi_action.setEnabled(True)
                self.rotate_action.setEnabled(True)
                self.scale_action.setEnabled(True) # Enable Scale Button
                
                self.control_panel.log(f"Loaded: {file_path}")
                self.image_canvas.set_mode(ImageCanvas.MODE_VIEW)
                self.control_panel.log("Ready. Use 'Set Scale', 'Pre-Rotate' or 'Draw ROI'.")
            else:
                self.control_panel.log("Error loading image.")

    # --- [NEW] Scale Calibration Logic ---
    def start_scale_mode(self):
        if self.display_image is None: return
        self.image_canvas.set_mode(ImageCanvas.MODE_CALIBRATE)
        self.control_panel.log("--- Set Scale Mode ---")
        self.control_panel.log("Draw a line along the scalebar.")

    def on_scale_measured(self, px_length):
        if px_length < 5:
            self.control_panel.log("Line too short. Cancelled.")
            self.image_canvas.set_mode(ImageCanvas.MODE_VIEW)
            return

        nm_length, ok = QInputDialog.getDouble(
            self, 
            "Set Scale", 
            f"Measured length: {px_length:.2f} pixels.\nEnter the physical length (nm):",
            100.0, 0.001, 100000.0, 2
        )

        if ok and nm_length > 0:
            pixel_size = nm_length / px_length
            self.control_panel.spin_pixel.setValue(pixel_size) 
            self.control_panel.log(f"Scale Set: {pixel_size:.4f} nm/pixel")
        else:
            self.control_panel.log("Scale setting cancelled.")

        self.image_canvas.set_mode(ImageCanvas.MODE_VIEW)

    def start_rotate_mode(self):
        if self.raw_image is None: return
        self.image_canvas.set_mode(ImageCanvas.MODE_ROTATE)
        self.control_panel.log("--- Pre-Rotation Mode ---")
        self.control_panel.log("LEFT Drag: Horizontal | RIGHT Drag: Vertical")

    def on_manual_rotate_finished(self, angle_step):
        self.current_angle += angle_step
        self.control_panel.log(f"Rotated by {angle_step:.2f} deg. Total: {self.current_angle:.2f}")
        self.display_image = PreProcessor.rotate_image(self.raw_image, self.current_angle)
        self.image_canvas.update_image(self.display_image)

    def start_roi_selection(self):
        if self.display_image is None: return
        self.image_canvas.set_mode(ImageCanvas.MODE_ROI)
        self.control_panel.log("--- ROI Selection Mode ---")
        self.control_panel.log("Click points -> Right Click to Finish")

    def on_roi_finished(self, points):
        self.control_panel.log("Processing ROI...")
        roi_gray, _ = PreProcessor.extract_roi(self.display_image, points)
        if roi_gray is None: return
        roi_enhanced = PreProcessor.enhance_contrast(roi_gray)
        self.current_roi, fine_angle = PreProcessor.auto_correct_radon(roi_enhanced)
        self.control_panel.log(f"Radon Fine Tune: {fine_angle:.2f} deg")
        self.manual_guide_x = []
        self.image_canvas.clear_manual_guides()
        self.run_measurement()

    def toggle_assist_mode(self):
        if self.control_panel.btn_assist.isChecked():
            self.image_canvas.set_mode(ImageCanvas.MODE_DEFINE_EDGES)
            self.control_panel.log("Mode: Manual Assist")
            self.control_panel.log("Click on specific edges (1 click = 1 edge). Right Click Clear.")
        else:
            self.image_canvas.set_mode(ImageCanvas.MODE_VIEW)
            self.control_panel.log("Mode: View")

    def on_guide_points_changed(self, points):
        self.manual_guide_x = points
        self.run_measurement()

    def run_measurement(self):
        if self.current_roi is None: return
        
        try:
            target_lines = self.control_panel.spin_lines.value()
            thresh_pct = self.control_panel.slider_thresh.value()
            pixel_size = self.control_panel.spin_pixel.value()
            is_ler_mode = self.control_panel.rb_ler.isChecked()
            
            profile, guide_pos, guide_neg = EdgeDetector.measure(
                self.current_roi, 
                target_lines=target_lines, 
                threshold_ratio=thresh_pct/100.0,
                priors=self.manual_guide_x 
            )
            
            if len(guide_pos) == 0 and len(guide_neg) == 0:
                self.control_panel.log("No edges found.")
                return

            map_pos, map_neg = None, None
            
            if is_ler_mode:
                self.control_panel.log("Analyzing Roughness (Per-Row)...")
                map_pos, map_neg = EdgeDetector.measure_roughness(
                    self.current_roi, guide_pos, guide_neg, 
                    absolute_threshold=None, 
                    threshold_ratio=thresh_pct/100.0
                )
                
                results_pos = RoughnessAnalyzer.analyze(map_pos, pixel_size_nm=pixel_size)
                results_neg = RoughnessAnalyzer.analyze(map_neg, pixel_size_nm=pixel_size)
                
                all_results = results_pos + results_neg
                avg_freqs, avg_psd = RoughnessAnalyzer.compute_average_psd(all_results)
                
                fit_curve, noise_floor, ler_unbiased = None, 0, 0
                if avg_psd is not None:
                    params, fit_curve, ler_unbiased = RoughnessAnalyzer.fit_palasantzas(avg_freqs, avg_psd)
                    if params: noise_floor = params['noise']
                
                valid_lers = [r['ler'] for r in all_results if r]
                avg_biased_ler = np.mean(valid_lers) if valid_lers else 0
                
                self.plot_canvas.plot_psd(results_pos, results_neg, avg_freqs, avg_psd, fit_curve, noise_floor)
                self.control_panel.log(f"LER (3s): {avg_biased_ler:.2f} nm | Unbiased: {ler_unbiased:.2f}")
                
                self.current_data_packet = {
                    "summary": {
                        "Filename": self.current_filename,
                        "Mean CD": "N/A", 
                        "Biased LER": f"{avg_biased_ler:.4f}",
                        "Unbiased LER": f"{ler_unbiased:.4f}"
                    },
                    "psd_data": (avg_freqs, avg_psd, fit_curve) if avg_psd is not None else None
                }
            else:
                self.plot_canvas.clear_plot()
                self.hist_canvas.clear_plot()
                self.control_panel.log("Skipping LER (CD Only mode)")
                self.current_data_packet = {"summary": {"Filename": self.current_filename}, "psd_data": None}

            cds = []
            for i in range(min(len(guide_pos), len(guide_neg))):
                 cd_val = guide_neg[i] - guide_pos[i]
                 if cd_val > 0: cds.append(cd_val)

            avg_cd_px = np.mean(cds) if cds else 0
            avg_cd_nm = avg_cd_px * pixel_size
            
            if avg_cd_nm > 0:
                self.control_panel.log(f"Mean CD: {avg_cd_nm:.2f} nm")
                if self.current_data_packet:
                    self.current_data_packet["summary"]["Mean CD"] = f"{avg_cd_nm:.4f}"

            if is_ler_mode and map_pos is not None:
                dist_data = []
                dist_type = "CD"
                
                if map_pos.shape[1] > 0 and map_neg.shape[1] > 0:
                    dist_type = "CD"
                    n_pairs = min(map_pos.shape[1], map_neg.shape[1])
                    for i in range(n_pairs):
                        row_cds = (map_neg[:, i] - map_pos[:, i]) * pixel_size
                        dist_data.extend(row_cds[~np.isnan(row_cds)])
                else:
                    dist_type = "Deviation"
                    for i in range(map_pos.shape[1]):
                        edge_data = map_pos[:, i]
                        valid_mask = ~np.isnan(edge_data)
                        if np.sum(valid_mask) > 10:
                            residuals = signal.detrend(edge_data[valid_mask], type='linear')
                            dist_data.extend(residuals * pixel_size)
                            
                    for i in range(map_neg.shape[1]):
                        edge_data = map_neg[:, i]
                        valid_mask = ~np.isnan(edge_data)
                        if np.sum(valid_mask) > 10:
                            residuals = signal.detrend(edge_data[valid_mask], type='linear')
                            dist_data.extend(residuals * pixel_size)
                            
                self.hist_canvas.plot_distribution(dist_data, dist_type)

            display_img = cv2.cvtColor(self.current_roi, cv2.COLOR_GRAY2BGR)
            h, w = display_img.shape[:2]
            
            norm_prof = profile / (np.max(profile)+1e-5) * (h - 10)
            prof_pts = []
            for i, v in enumerate(norm_prof):
                prof_pts.append((i, h - int(v)))
            cv2.polylines(display_img, [np.array(prof_pts, np.int32)], False, (0, 255, 255), 1)

            if map_pos is not None:
                def draw_rough_edge(edge_map_col, color):
                    points = []
                    for y in range(h):
                        x = edge_map_col[y]
                        if not np.isnan(x): points.append([int(x), y])
                    if len(points) > 1:
                        pts_array = np.array(points, np.int32).reshape((-1, 1, 2))
                        cv2.polylines(display_img, [pts_array], False, color, 1)
                for i in range(map_pos.shape[1]): draw_rough_edge(map_pos[:, i], (0, 0, 255))
                for i in range(map_neg.shape[1]): draw_rough_edge(map_neg[:, i], (255, 0, 0))
            else:
                for x in guide_pos: cv2.line(display_img, (int(x), 0), (int(x), h), (0, 0, 255), 2)
                for x in guide_neg: cv2.line(display_img, (int(x), 0), (int(x), h), (255, 0, 0), 2)
            
            self.image_canvas.update_image(display_img)
            self.image_canvas.draw_result_lines(None, None) 
            
        except Exception as e:
            print(f"Error: {e}")
            self.control_panel.log(f"Error: {str(e)}")
            QMessageBox.critical(self, "Error", str(e))

    def export_results(self):
        if not self.current_data_packet:
            QMessageBox.warning(self, "Warning", "No results to export.")
            return
        default_name = f"Report_{self.current_filename}.csv"
        path, _ = QFileDialog.getSaveFileName(self, "Save Report", default_name, "CSV Files (*.csv)")
        if path:
            success, msg = Exporter.save_results(path, self.current_data_packet)
            if success:
                self.control_panel.log(f"Saved: {path}")
                QMessageBox.information(self, "Success", "Exported.")
            else:
                QMessageBox.critical(self, "Export Failed", msg)