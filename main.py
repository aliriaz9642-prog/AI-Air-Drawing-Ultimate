import cv2
from camera import Camera
from hand_tracking import HandTracker
from drawing_engine import DrawingEngine
import numpy as np

# ------------------------
# SYSTEM INIT
# ------------------------
cam = Camera()
hand = HandTracker()
draw_engine = DrawingEngine()

font = cv2.FONT_HERSHEY_SIMPLEX

# ------------------------
# HISTORY STACK FOR UNDO
# ------------------------
history = []      # store previous canvas states
max_history = 20  # max undo steps

# ------------------------
# HELPER FUNCTIONS
# ------------------------
def save_history():
    """Save current canvas state for undo."""
    if len(history) >= max_history:
        history.pop(0)  # remove oldest if exceeding limit
    history.append(draw_engine.canvas.copy())

def undo():
    """Restore last canvas state."""
    if history:
        draw_engine.canvas[:] = history.pop()

# ------------------------
# MAIN LOOP
# ------------------------
while True:
    frame = cam.read()
    if frame is None:
        break

    # HAND DETECTION
    hand.find_hand(frame)
    point = hand.get_index_finger(frame)
    fingers = hand.fingers_up()  # [index, middle, ring, pinky]

    # GESTURE LOGIC
    if point and fingers:
        x, y = point

        # ✍️ DRAW MODE (index finger up)
        if fingers == [1, 0, 0, 0]:
            save_history()  # save before drawing
            draw_engine.draw(x, y)
            cv2.circle(frame, (x, y), 8, draw_engine.color, cv2.FILLED)

        # 🎨 COLOR CHANGE (index + middle)
        elif fingers == [1, 1, 0, 0]:
            draw_engine.change_color()
            draw_engine.reset()
            cv2.putText(frame, "COLOR CHANGED", (30, 60),
                        font, 1, draw_engine.color, 3)

        # 🧽 ERASER (fist)
        elif fingers == [0, 0, 0, 0]:
            save_history()  # save before erasing
            draw_engine.erase(x, y)
            cv2.circle(frame, (x, y), 20, (0, 0, 255), cv2.FILLED)
            cv2.putText(frame, "ERASER", (30, 60), font, 1, (0,0,255), 3)

        # 🗑️ CLEAR SCREEN (open palm)
        elif fingers == [1, 1, 1, 1]:
            save_history()  # save before clearing
            draw_engine.clear()
            cv2.putText(frame, "CANVAS CLEARED", (30, 60), font, 1, (0,255,255), 3)

        # ✨ UNDO LAST STROKE (thumb up + index) [gesture placeholder]
        # If thumb detection unavailable, you can press 'u' key to undo
        # Uncomment below if you implement gesture detection for undo
        # elif fingers == [1,0,0,0,1]:
        #     undo()

    else:
        draw_engine.reset()

    # ------------------------
    # COMBINE FRAME + CANVAS
    # ------------------------
    combined = cv2.addWeighted(frame, 1, draw_engine.canvas, 1, 0)

    # ------------------------
    # COLOR INDICATOR BOX
    # ------------------------
    cv2.rectangle(combined, (20, 20), (80, 80), draw_engine.color, -1)
    cv2.putText(combined, "COLOR", (20, 115), font, 0.6, (255,255,255), 2)

    # ------------------------
    # SHOW LIVE
    # ------------------------
    cv2.imshow("AI Air Drawing System", combined)

    # ------------------------
    # EXIT / UNDO KEYS
    # ------------------------
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC to exit
        draw_engine.apply_glow(intensity=0.7)
        cv2.imshow("AI Air Drawing System - Final Glow", draw_engine.canvas)
        cv2.waitKey(0)
        cv2.imwrite("final_output.png", draw_engine.canvas)
        break
    elif key == ord('u'):  # press 'u' to undo last stroke
        undo()

# RELEASE CAMERA
cam.release()
cv2.destroyAllWindows()
