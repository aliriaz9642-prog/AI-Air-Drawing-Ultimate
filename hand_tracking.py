import cv2
import mediapipe as mp

class HandTracker:
    def __init__(self, detection_conf=0.7, track_conf=0.7):
        # MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=detection_conf,
            min_tracking_confidence=track_conf
        )

        self.mp_draw = mp.solutions.drawing_utils
        self.results = None

    def find_hand(self, frame):
        """
        Process frame and detect hand landmarks
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(rgb)
        return self.results

    def get_index_finger(self, frame):
        """
        Return (x, y) of index finger tip
        """
        if self.results and self.results.multi_hand_landmarks:
            hand = self.results.multi_hand_landmarks[0]
            h, w, _ = frame.shape
            lm = hand.landmark[8]  # Index finger tip
            return int(lm.x * w), int(lm.y * h)
        return None

    def fingers_up(self):
        """
        Detect which fingers are up
        Returns list: [index, middle, ring, pinky]
        """
        fingers = [0, 0, 0, 0]

        if not self.results or not self.results.multi_hand_landmarks:
            return fingers

        hand = self.results.multi_hand_landmarks[0]
        lm = hand.landmark

        # Tip IDs
        tips = [8, 12, 16, 20]

        for i, tip in enumerate(tips):
            if lm[tip].y < lm[tip - 2].y:
                fingers[i] = 1

        return fingers
