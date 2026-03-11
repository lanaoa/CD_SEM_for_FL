from PyQt5.QtWidgets import QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QGraphicsLineItem, QGraphicsPolygonItem
from PyQt5.QtCore import Qt, pyqtSignal, QPointF
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QPolygonF
import numpy as np
import math

class ImageCanvas(QGraphicsView):
    """
    Enhanced QGraphicsView for SEM image interaction.
    Features include pan/zoom, polygonal ROI selection, manual edge seeding, 
    angular calibration, and scale-bar measurement.
    """
    mouse_moved = pyqtSignal(int, int)
    roi_finished = pyqtSignal(list)
    rotation_finished = pyqtSignal(float)
    guide_points_changed = pyqtSignal(list) 
    scale_measured = pyqtSignal(float)

    # Interaction Modes
    MODE_VIEW = 0
    MODE_ROTATE = 1
    MODE_ROI = 2
    MODE_DEFINE_EDGES = 3
    MODE_CALIBRATE = 4

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        
        self.pixmap_item = QGraphicsPixmapItem()
        self.scene.addItem(self.pixmap_item)
        
        self.mode = self.MODE_VIEW
        
        # Transient storage for interaction states
        self.temp_points = []
        self.temp_line = None
        self.temp_polygon = None
        
        # Metrology-specific overlays
        self.manual_guides = []     
        self.manual_guide_x = []    
        self.result_lines = []
        
        self.setRenderHint(QPainter.Antialiasing, False)
        self.setDragMode(QGraphicsView.NoDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.setBackgroundBrush(Qt.black)
        
        self._is_panning = False
        self._last_mouse_pos = QPointF()

    def reset_canvas(self):
        """Clears all graphics items and resets the canvas state."""
        self.scene.clear()
        self.pixmap_item = QGraphicsPixmapItem()
        self.scene.addItem(self.pixmap_item)
        self.mode = self.MODE_VIEW
        self.temp_points = []
        self._clear_temp_items()
        self.result_lines = []
        self.manual_guides = []
        self.manual_guide_x = []
        self.guide_points_changed.emit([])
        self.setCursor(Qt.ArrowCursor)

    def update_image(self, cv_img):
        """
        Updates the displayed image.
        
        Args:
            cv_img (numpy.ndarray): OpenCV image array (BGR or Grayscale).
        """
        if cv_img is None: 
            return
            
        height, width, channel = cv_img.shape
        bytes_per_line = 3 * width
        # Convert BGR to RGB for Qt display
        q_img = QImage(cv_img.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        pixmap = QPixmap.fromImage(q_img)
        self.pixmap_item.setPixmap(pixmap)
        self.scene.setSceneRect(0, 0, width, height)
        # Ensure image is initially fully visible
        self.fitInView(self.scene.sceneRect(), Qt.KeepAspectRatio)

    def set_mode(self, mode):
        """Configures the interaction mode and updates the mouse cursor."""
        self.mode = mode
        self.temp_points = []
        self._clear_temp_items()
        
        if mode == self.MODE_DEFINE_EDGES:
            self.setCursor(Qt.PointingHandCursor)
        elif mode in [self.MODE_ROTATE, self.MODE_ROI, self.MODE_CALIBRATE]:
            self.setCursor(Qt.CrossCursor)
            if mode != self.MODE_CALIBRATE: 
                self.clear_manual_guides()
        else:
            self.setCursor(Qt.ArrowCursor)

    def clear_manual_guides(self):
        """Removes all manual edge seeds from the scene."""
        for item in self.manual_guides:
            self.scene.removeItem(item)
        self.manual_guides = []
        self.manual_guide_x = []
        self.guide_points_changed.emit([])

    def _clear_temp_items(self):
        """Cleans up transient visual items (lines/polygons used during drawing)."""
        if self.temp_line:
            self.scene.removeItem(self.temp_line)
            self.temp_line = None
        if self.temp_polygon:
            self.scene.removeItem(self.temp_polygon)
            self.temp_polygon = None

    def draw_result_lines(self, edges_pos, edges_neg):
        """
        Draws metrology results (detected edges) as colorful line overlays.

        Args:
            edges_pos (numpy.ndarray): 2D array of coordinates for positive edges.
            edges_neg (numpy.ndarray): 2D array of coordinates for negative edges.
        """
        for line in self.result_lines: 
            self.scene.removeItem(line)
        self.result_lines = []
        
        pen_red = QPen(Qt.red, 1)
        pen_blue = QPen(Qt.blue, 1)
        
        def draw_lines(edges, pen):
            if edges is None: 
                return
            for i in range(edges.shape[1]):
                col_data = edges[:, i]
                valid_mask = ~np.isnan(col_data)
                valid_y = np.where(valid_mask)[0]
                valid_x = col_data[valid_mask]
                if len(valid_x) > 1:
                    # Draw in steps to reduce item count for large images
                    step = 5
                    for k in range(0, len(valid_x)-step, step):
                        x1, y1 = valid_x[k], valid_y[k]
                        x2, y2 = valid_x[k+step], valid_y[k+step]
                        l = QGraphicsLineItem(x1, y1, x2, y2)
                        l.setPen(pen)
                        self.scene.addItem(l)
                        self.result_lines.append(l)

        if isinstance(edges_pos, np.ndarray):
            draw_lines(edges_pos, pen_red)
            draw_lines(edges_neg, pen_blue)

    # --- Mouse Events ---

    def mousePressEvent(self, event):
        scene_pos = self.mapToScene(event.pos())
        x, y = scene_pos.x(), scene_pos.y()

        # Handle manual edge seeding
        if self.mode == self.MODE_DEFINE_EDGES:
            if event.button() == Qt.LeftButton:
                h = self.scene.height()
                line = QGraphicsLineItem(x, 0, x, h)
                line.setPen(QPen(Qt.yellow, 1, Qt.DashLine))
                self.scene.addItem(line)
                self.manual_guides.append(line)
                self.manual_guide_x.append(x)
                self.guide_points_changed.emit(self.manual_guide_x)
                return
            elif event.button() == Qt.RightButton:
                self.clear_manual_guides()
                return

        # Start calibration or rotation line
        if self.mode == self.MODE_CALIBRATE:
            if event.button() == Qt.LeftButton:
                self.temp_points = [(x, y)]
                return
            elif event.button() == Qt.RightButton:
                self.set_mode(self.MODE_VIEW)
                return

        if self.mode == self.MODE_ROTATE:
            if event.button() == Qt.LeftButton or event.button() == Qt.RightButton:
                self.temp_points = [(x, y)] 
                return

        # Start/Update ROI polygon
        if self.mode == self.MODE_ROI:
            if event.button() == Qt.LeftButton:
                self.temp_points.append((x, y))
                self._update_roi_visual() 
                return
            elif event.button() == Qt.RightButton:
                if len(self.temp_points) > 2:
                    self.roi_finished.emit(self.temp_points)
                    self.set_mode(self.MODE_VIEW) 
                return

        # Handle viewport panning
        if event.button() == Qt.RightButton and self.mode not in [self.MODE_ROTATE, self.MODE_CALIBRATE]:
            self._is_panning = True
            self._last_mouse_pos = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        scene_pos = self.mapToScene(event.pos())
        self.mouse_moved.emit(int(scene_pos.x()), int(scene_pos.y()))
        
        # Update transient visual elements during drag interactions
        if (self.mode == self.MODE_ROTATE or self.mode == self.MODE_CALIBRATE) and len(self.temp_points) == 1:
            start_pt = self.temp_points[0]
            end_pt = (scene_pos.x(), scene_pos.y())
            if not self.temp_line:
                self.temp_line = QGraphicsLineItem()
                color = Qt.cyan if self.mode == self.MODE_CALIBRATE else Qt.green
                self.temp_line.setPen(QPen(color, 2))
                self.scene.addItem(self.temp_line)
            self.temp_line.setLine(start_pt[0], start_pt[1], end_pt[0], end_pt[1])

        if self.mode == self.MODE_ROI and len(self.temp_points) > 0:
            last_pt = self.temp_points[-1]
            if not self.temp_line:
                self.temp_line = QGraphicsLineItem()
                self.temp_line.setPen(QPen(Qt.red, 1, Qt.DashLine))
                self.scene.addItem(self.temp_line)
            self.temp_line.setLine(last_pt[0], last_pt[1], scene_pos.x(), scene_pos.y())

        if self._is_panning:
            delta = event.pos() - self._last_mouse_pos
            self._last_mouse_pos = event.pos()
            hs = self.horizontalScrollBar()
            vs = self.verticalScrollBar()
            hs.setValue(hs.value() - delta.x())
            vs.setValue(vs.value() - delta.y())
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        # Finalize scale measurement
        if self.mode == self.MODE_CALIBRATE and len(self.temp_points) == 1:
            scene_pos = self.mapToScene(event.pos())
            end_pt = (scene_pos.x(), scene_pos.y())
            start_pt = self.temp_points[0]
            self.temp_points = []
            self._clear_temp_items()
            
            if event.button() == Qt.LeftButton:
                dx = end_pt[0] - start_pt[0]
                dy = end_pt[1] - start_pt[1]
                distance = math.hypot(dx, dy)
                self.scale_measured.emit(distance)

        # Finalize angular rotation
        if self.mode == self.MODE_ROTATE and len(self.temp_points) == 1:
            scene_pos = self.mapToScene(event.pos())
            end_pt = (scene_pos.x(), scene_pos.y())
            start_pt = self.temp_points[0]
            self.temp_points = [] 
            self._clear_temp_items()
            dx = end_pt[0] - start_pt[0]
            dy = end_pt[1] - start_pt[1]
            angle_deg = math.degrees(math.atan2(dy, dx))
            rotate_angle = 0.0
            if event.button() == Qt.LeftButton: 
                rotate_angle = angle_deg
            elif event.button() == Qt.RightButton: 
                rotate_angle = angle_deg - 90
            self.rotation_finished.emit(rotate_angle)

        if event.button() == Qt.RightButton:
            self._is_panning = False
            if self.mode == self.MODE_VIEW: 
                self.setCursor(Qt.ArrowCursor)
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        """Standard wheel-based zooming around the mouse cursor."""
        if self.pixmap_item.pixmap().isNull(): 
            return
        zoom_in = 1.25
        zoom_out = 1 / zoom_in
        old_pos = self.mapToScene(event.pos())
        factor = zoom_in if event.angleDelta().y() > 0 else zoom_out
        self.scale(factor, factor)
        new_pos = self.mapToScene(event.pos())
        delta = new_pos - old_pos
        self.translate(delta.x(), delta.y())

    def _update_roi_visual(self):
        """Updates the polygonal ROI display while drawing."""
        if not self.temp_polygon:
            self.temp_polygon = QGraphicsPolygonItem()
            self.temp_polygon.setPen(QPen(Qt.red, 2))
            self.scene.addItem(self.temp_polygon)
        poly = QPolygonF()
        for p in self.temp_points: 
            poly.append(QPointF(p[0], p[1]))
        self.temp_polygon.setPolygon(poly)