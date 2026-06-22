import cv2
import time
import math
import numpy as np

# Inherit matching layout colors from parent configuration
HUD_GREEN, HUD_AMBER, HUD_RED = (0, 255, 65), (0, 191, 255), (0, 0, 200)

def draw_tactical_map(state):
    m_sz = 600
    m_img = np.full((m_sz, m_sz, 3), (10, 15, 10), dtype=np.uint8)
    ctr = m_sz // 2
    for r in [50, 100, 150, 200, 250]: 
        cv2.circle(m_img, (ctr, ctr), r, (20, 40, 20), 1)
    
    sweep_angle = (time.time() * 90) % 360
    sx, sy = int(ctr + 280 * math.cos(math.radians(sweep_angle))), int(ctr + 280 * math.sin(math.radians(sweep_angle)))
    cv2.line(m_img, (ctr, ctr), (sx, sy), HUD_GREEN, 2)
    
    cv2.rectangle(m_img, (340, 20), (590, 320), (15, 25, 15), -1)
    cv2.rectangle(m_img, (340, 20), (590, 320), HUD_GREEN, 1)
    cv2.putText(m_img, f"TARGETS: {len(state['logged_names'])}", (350, 45), 1, 1, HUD_AMBER, 1)
    
    for i, (name, ts, f_img, dist) in enumerate(reversed(state["detection_log"][-5:])):
        y = 65 + (i * 50)
        col = HUD_GREEN if name != "UNKNOWN" else HUD_RED
        if f_img is not None: 
            m_img[y:y+40, 350:390] = f_img
        cv2.putText(m_img, f"{ts} {name[:10]}", (400, y + 15), 1, 0.7, col, 1)
        cv2.putText(m_img, f"RANGE: {dist}m", (400, y + 35), 1, 0.7, HUD_AMBER, 1)
    
    for x in range(20, 300, 5):
        h = int(15 * math.sin(time.time() * 10 + x)) if state["com_connected"] else 2
        cv2.line(m_img, (x, 585), (x, 585 - h), HUD_GREEN, 1)
    return m_img

def map_mouse_callback(event, x, y, flags, state):
    if event == cv2.EVENT_LBUTTONDBLCLK:
        state["map_fs"] = not state["map_fs"]
        if state["map_fs"]:
            cv2.setWindowProperty("sensor_node", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.setWindowProperty("sensor_node", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
