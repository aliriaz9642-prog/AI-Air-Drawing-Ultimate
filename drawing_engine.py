import cv2
import numpy as np
import time

class DrawingEngine:
    def __init__(self):
        # Canvas
        self.canvas = np.zeros((720, 1280, 3), dtype=np.uint8)

        # Drawing state
        self.prev_x, self.prev_y = None, None
        self.color = (255, 0, 255)
        self.thickness = 6
        self.eraser_thickness = 40

        # Color system
        self.colors = [
            (255, 0, 255),  # Purple
            (255, 0, 0),    # Blue
            (0, 255, 0),    # Green
            (0, 0, 255),    # Red
            (0, 255, 255)   # Yellow
        ]
        self.color_index = 0

        # 🔒 Color change control
        self.last_color_change = 0
        self.color_cooldown = 0.8

        # Kalman filter setup
        self.kalman_x = cv2.KalmanFilter(4, 2)
        self.kalman_y = cv2.KalmanFilter(4, 2)

        # Measurement matrix
        self.kalman_x.measurementMatrix = np.array([[1,0,0,0],[0,1,0,0]], np.float32)
        self.kalman_x.transitionMatrix = np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]], np.float32)
        self.kalman_x.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03

        self.kalman_y = self.kalman_x  # reuse same setup

    def draw(self, x, y):
        # Kalman prediction for smooth motion
        meas = np.array([[np.float32(x)], [np.float32(y)]])
        pred = self.kalman_x.predict()
        state = self.kalman_x.correct(meas)
        smooth_x, smooth_y = int(state[0]), int(state[1])

        if self.prev_x is None or self.prev_y is None:
            self.prev_x, self.prev_y = smooth_x, smooth_y
            return

        cv2.line(
            self.canvas,
            (self.prev_x, self.prev_y),
            (smooth_x, smooth_y),
            self.color,
            self.thickness,
            cv2.LINE_AA
        )

        self.prev_x, self.prev_y = smooth_x, smooth_y

    def erase(self, x, y):
        cv2.circle(self.canvas, (x, y), self.eraser_thickness, (0, 0, 0), -1)

    def change_color(self):
        current_time = time.time()
        if current_time - self.last_color_change >= self.color_cooldown:
            self.color_index = (self.color_index + 1) % len(self.colors)
            self.color = self.colors[self.color_index]
            self.last_color_change = current_time

    def reset(self):
        self.prev_x, self.prev_y = None, None

    def clear(self):
        self.canvas[:] = 0
        self.reset()

    # ----------------------------
    # Phase 3: Glow effect helper
    # ----------------------------
    def apply_glow(self, intensity=0.6):
        # Simple glow using Gaussian blur
        blur = cv2.GaussianBlur(self.canvas, (15, 15), 0)
        self.canvas = cv2.addWeighted(self.canvas, 1.0, blur, intensity, 0)
