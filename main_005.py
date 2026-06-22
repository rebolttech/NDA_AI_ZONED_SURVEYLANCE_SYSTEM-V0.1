
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="face_recognition_models")

import cv2
import threading
import numpy as np
import tkinter as tk
from datetime import datetime
import time
import math
import os
import psutil
import serial
import shutil
from ultralytics import YOLO
import face_recognition

# --- HUD COLOR PALETTE ---
HUD_GREEN, HUD_AMBER, HUD_RED = (0, 255, 65), (0, 191, 255), (0, 0, 200)
BG_TACTICAL, BG_OLIVE = (12, 15, 12), (20, 30, 20)

try:
    ai_engine = YOLO('yolov8n.pt') 
except Exception:
    ai_engine = None

known_face_encodings, known_face_names = [], []

def load_face_db():
    global known_face_encodings, known_face_names
    known_face_encodings, known_face_names = [], []
    if os.path.exists("known_faces"):
        files = [f for f in os.listdir("known_faces") if f.lower().endswith((".jpg", ".png", ".jpeg"))]
        for file in files:
            try:
                img = face_recognition.load_image_file(f"known_faces/{file}")
                encs = face_recognition.face_encodings(img)
                if len(encs) > 0:
                    known_face_encodings.append(encs[0])
                    known_face_names.append(os.path.splitext(file)[0])
            except Exception: 
                pass

load_face_db()

# --- HELPER FUNCTIONS ---
def apply_digital_zoom(frame, zoom_factor):
    """
    Slices and crops a frame matrix based on a zoom multiplier rate,
    then expands it back to uniform screen size boundaries.
    """
    if zoom_factor <= 1.0 or frame is None:
        return frame
    h, w, c = frame.shape
    new_w, new_h = int(w / zoom_factor), int(h / zoom_factor)
    center_x, center_y = w // 2, h // 2
    x1 = max(0, center_x - new_w // 2)
    y1 = max(0, center_y - new_h // 2)
    x2, y2 = min(w, x1 + new_w), min(h, y1 + new_h)
    return cv2.resize(frame[y1:y2, x1:x2], (w, h))

# --- LIVE STATE MANAGEMENT DICTIONARY ---
state = {
    "target_node_ip": "192.168.137.10", 
    "active_zone_windows": {},
    "zone_windows_to_close": [],
    
    # Fully Integrated Control Trackers
    "primary_fullscreen_cam": None,  # Holds locked stream URL string, or None for multi-grid
    "zoom_level": 1.0,               # Active scaling value
    "capture_trigger": False,

    "ai_mode": False, "restart": False, "running": True,
    "show_map": False, "map_fs": False,
    "com_connected": False, "show_grid": True,
    "serial_data": "0.000, 0.000", "detection_log": [],
    "logged_names": set(), "show_control": False, "control_fs": False,
    "show_map_window": False,
    "topology_nodes": [],
    "toast_msg": "", "toast_timer": 0,
    "purge_confirm": False, "purge_timer": 0,
    "com_port": "COM7"

}

button_regions = {}

if not os.path.exists("captures"): os.makedirs("captures")
def get_log_dir(): return f"captures/logs/{datetime.now().strftime('%Y-%m-%d')}"

def serial_manager():
    while state["running"]:
        if not state["com_connected"]:
            try:
                ser = serial.Serial(state["com_port"], 9600, timeout=1)
                state["com_connected"] = True
                while state["running"] and state["com_connected"]:
                    raw = ser.readline().decode('utf-8', errors='ignore').strip()
                    if raw: state["serial_data"] = raw
                    time.sleep(0.1)
                ser.close()
            except Exception:
                state["com_connected"] = False
                time.sleep(5)
        time.sleep(1)

def camera_reader(cam_source, cam_name, frame_dict, stop_event, lock, frame_count_dict):
    cap = None
    last_frame_time = time.time()
    
    while not stop_event.is_set():
        try:
            if cap is None or not cap.isOpened():
                time.sleep(0.1) 
                cap = cv2.VideoCapture(cam_source)
                
                if not str(cam_source).isdigit():
                    cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 1500) 
                
                if not cap.isOpened(): 
                    time.sleep(2)
                    continue
                last_frame_time = time.time()

            if stop_event.is_set():
                break

            ret, frame = cap.read()
            
            if not ret or frame is None:
                if time.time() - last_frame_time > 3.0: 
                    if cap: cap.release(); cap = None
                    time.sleep(1)
                continue

            last_frame_time = time.time()
            
            with lock:
                frame_dict[cam_source] = frame
                frame_count_dict[cam_source] = frame_count_dict.get(cam_source, 0) + 1
                
        except Exception:
            if cap: cap.release(); cap = None
            time.sleep(2)
            
    if cap: 
        cap.release()

def apply_zoom(frame, zoom_factor):
    if zoom_factor <= 1.0: return frame
    h, w = frame.shape[:2]
    nh, nw = int(h / zoom_factor), int(w / zoom_factor)
    y1, x1 = (h - nh) // 2, (w - nw) // 2
    return cv2.resize(frame[y1:y1+nh, x1:x1+nw], (w, h))

def annotate_frame(frame, cam_name, frame_num, connected, size, ai_active, ram_usage):
    w, h = size
    if not connected or frame is None:
        frame = np.full((h, w, 3), BG_OLIVE, dtype=np.uint8)
        cv2.putText(frame, f">> ERR: {cam_name}", (10, 20), 1, 0.7, HUD_RED, 1)
        return frame
    
    if ai_active and ai_engine:
        for r in ai_engine(frame, verbose=False, stream=True): frame = r.plot()
        if frame_num % 5 == 0:
            rgb_small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            rgb_small = cv2.cvtColor(rgb_small, cv2.COLOR_BGR2RGB)
            face_locs = face_recognition.face_locations(rgb_small)
            face_encs = face_recognition.face_encodings(rgb_small, face_locs)
            for (t, r, b, l), enc in zip(face_locs, face_encs):
                name = "UNKNOWN"
                if known_face_encodings:
                    matches = face_recognition.compare_faces(known_face_encodings, enc, tolerance=0.5)
                    if any(matches): 
                        name = known_face_names[matches.index(True)]
                
                face_height = (b - t) * 2
                dist_est = round(200 / face_height, 1) if face_height > 0 else 0.0

                if name not in state["logged_names"]:
                    log_path = get_log_dir()
                    if not os.path.exists(log_path): os.makedirs(log_path)
                    face_img = frame[t*2:b*2, l*2:r*2].copy()
                    if face_img.size > 0:
                        cv2.imwrite(f"{log_path}/{datetime.now().strftime('%H%M%S')}_{name}.jpg", face_img)
                        state["detection_log"].append((name, datetime.now().strftime("%H:%M:%S"), cv2.resize(face_img, (40, 40)), dist_est))
                        state["logged_names"].add(name)
                        if name == "UNKNOWN": state["show_map"] = True

                cv2.rectangle(frame, (l*2, t*2), (r*2, b*2), HUD_AMBER, 2)
                cv2.putText(frame, f"{name} {dist_est}m", (l*2, t*2 - 10), 1, 0.8, HUD_AMBER, 1)

    frame = cv2.resize(frame, (w, h))
    if state["show_grid"]:
        grid_col = (0, 0, 200) if ram_usage > 80 else (0, 0, 0)
        for i in range(0, h, 4): cv2.line(frame, (0, i), (w, i), grid_col, 1)
    cv2.putText(frame, f">> FEED: {cam_name}", (10, 20), 1, 0.7, HUD_GREEN if not ai_active else HUD_AMBER, 1)
    return frame

def load_camera_config(filename="cameras.txt", active_node_ip="192.168.137.10"):
    config = {}
    if not os.path.exists(filename):
        with open(filename, "w") as f:
            f.write("# Format: ZONE_IP->STREAM_URL=ZONE_NAME\n192.168.137.10->0=SEC_ALPHA\n")
        return config

    
    with open(filename, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "->" not in line or "=" not in line:
                continue
            
            node_prefix, cam_data = line.split("->", 1)
            node_prefix = node_prefix.strip()
            
            if node_prefix != active_node_ip:
                continue
                
            source, zone = cam_data.rsplit("=", 1)
            source, zone = source.strip(), zone.strip()
            
            if source.isdigit():
                config[int(source)] = zone
            else:
                config[source] = zone
                
    return config

def configure_stream_transport(url):
    if str(url).startswith("udp://"):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "protocol_whitelist;file,rtp,udp"
    elif str(url).startswith("rtsp://"):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
    else:
        if "OPENCV_FFMPEG_CAPTURE_OPTIONS" in os.environ:
            del os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"]

def sensor_mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDBLCLK:
        state["map_fs"] = not state["map_fs"]

def map_mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        try:
            import map as map_module
            map_module.handle_map_click(x, y, state)
        except Exception:
            pass
    elif event == cv2.EVENT_LBUTTONDBLCLK:
        state["map_fs"] = not state["map_fs"]

def control_mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDBLCLK:
        state["control_fs"] = not state["control_fs"]

def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        # 1. Full-Screen Interactive Operation Intercept Loop
        if state.get("primary_fullscreen_cam") is not None:
            # Fixed coordinate fallback removes dependency on local main() variables
            h_height = 95 
            
            # Button Hit Bounds: << RETURN
            if 10 <= x <= 140 and (h_height + 15) <= y <= (h_height + 45):
                state["primary_fullscreen_cam"] = None
                state["zoom_level"] = 1.0
                return
            
            # Button Hit Bounds: Secondary Navigation Control Row
            for key in ["ZOOM_IN", "ZOOM_OUT", "CAPTURE"]:
                if key in button_regions:
                    rx1, ry1, rx2, ry2 = button_regions[key]
                    if rx1 <= x <= rx2 and ry1 <= y <= ry2:
                        if key == "ZOOM_IN": state["zoom_level"] = min(8.0, state.get("zoom_level", 1.0) + 0.5)
                        elif key == "ZOOM_OUT": state["zoom_level"] = max(1.0, state.get("zoom_level", 1.0) - 0.5)
                        elif key == "CAPTURE": state["capture_trigger"] = True
                        return
            return # Block sub-grid leak clicks while full screen view is working

        # 2. Standard Multi-Grid View Operation Intercept Loop
        for key, (rx1, ry1, rx2, ry2) in list(button_regions.items()):
            if rx1 <= x <= rx2 and ry1 <= y <= ry2:
                if key == "RECONNECT": state["restart"] = True
                elif key == "AI_TOGGLE": state["ai_mode"] = not state["ai_mode"]
                elif key == "MAP_POP": state["show_map"] = not state["show_map"]
                elif key == "PURGE_LOGS": 
                    if not state["purge_confirm"]: state["purge_confirm"], state["purge_timer"] = True, time.time()
                    else:
                        shutil.rmtree(get_log_dir(), ignore_errors=True)
                        state["detection_log"], state["logged_names"] = [], set()
                        state["toast_msg"], state["toast_timer"], state["purge_confirm"] = "ARCHIVE PURGE COMPLETE", time.time(), False
                elif key == "SCAN_LINES": state["show_grid"] = not state["show_grid"]
                elif key == "EXIT": state["running"] = False
                elif key == "CONTROL_POP": state["show_control"] = not state["show_control"]
                elif key == "MAP_TOGGLE": state["show_map_window"] = not state["show_map_window"]
                else: 
                    # Isolate dynamic zone dashboard navigation rows safely
                    if isinstance(key, str) and "." in key:
                        zone_ip = key
                        state["target_node_ip"] = zone_ip
                        if zone_ip not in state["active_zone_windows"]:
                            zone_config = load_camera_config("cameras.txt", zone_ip)
                            if zone_config:
                                state["active_zone_windows"][zone_ip] = {
                                    "window_name": f"Zone_Feed_{zone_ip}",
                                    "cam_sources": list(zone_config.keys()),
                                    "config": zone_config,
                                    "initialized": False
                                }
                    else:
                        # Clicking a grid tile sets the active locked camera view
                        state["primary_fullscreen_cam"] = key
                break


def configure_stream_transport(url):
    
    if str(url).startswith("udp://"):
        # Configure protocols optimization for raw UDP/RTP pipelines
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "protocol_whitelist;file,rtp,udp"
    elif str(url).startswith("rtsp://"):
        # Enforce error-checked stable TCP fallback for traditional RTSP nodes
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
    else:
        # Clear hardware transport blocks for default physical USB webcams
        if "OPENCV_FFMPEG_CAPTURE_OPTIONS" in os.environ:
            del os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"]

def main():
    root = tk.Tk(); root.withdraw(); sw, sh = root.winfo_screenwidth(), root.winfo_screenheight(); root.destroy()
    header_h = 95
    threading.Thread(target=serial_manager, daemon=True).start()
    
    cv2.namedWindow("Surveillance", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("Surveillance", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setMouseCallback("Surveillance", mouse_callback)
    
    frame_dict, frame_count_dict = {}, {}
    lock = threading.Lock()
    sensor_window_initialized = False
    map_window_initialized = False
    control_window_initialized = False
    last_known_node = None

    while state["running"]:
        stop_event = threading.Event()
        state["restart"] = False
        
        current_node = state.get("target_node_ip", "192.168.137.10")
        last_known_node = current_node
        
        camera_config = load_camera_config("cameras.txt", current_node)
        
        # --- FIXED: COMBINE ACTIVE MAIN FEEDS WITH ALL OPEN WINDOW FEEDS ---
        # This keeps threads running for secondary windows even when the main zone flips
        aggregated_sources = set(camera_config.keys())
        aggregated_config = camera_config.copy()
        
        for zone_ip, z_data in state["active_zone_windows"].items():
            for src in z_data["cam_sources"]:
                aggregated_sources.add(src)
                aggregated_config[src] = z_data["config"][src]
                
        camera_sources = list(aggregated_sources)
        # ------------------------------------------------------------------
        
        for src in camera_sources:
            configure_stream_transport(src)
            
        with lock:
            # ONLY clear keys that are no longer needed anywhere to prevent drops
            for existing_key in list(frame_dict.keys()):
                if existing_key not in camera_sources:
                    del frame_dict[existing_key]
                    del frame_count_dict[existing_key]


            
        threads = [threading.Thread(target=camera_reader, args=(s, aggregated_config[s], frame_dict, stop_event, lock, frame_count_dict), daemon=True) for s in camera_sources]

        for t in threads: 
            t.start()

        # ==========================================================
        # RUNNING PHASE SUB-LOOP (Keeps UI moving at 60 FPS)
        # ==========================================================
        while not state["restart"] and state["running"]:
            if state.get("target_node_ip") != last_known_node:
                state["restart"] = True
                # Remove any full-cam maximum lock to prevent layout distortion on switch
                state["full_cam"] = None 
                break

                
            if state["toast_msg"] and time.time() - state["toast_timer"] > 3: 
                state["toast_msg"] = ""
            if state["purge_confirm"] and time.time() - state["purge_timer"] > 3: 
                state["purge_confirm"] = False
                
            cpu_u, ram_u = psutil.cpu_percent(), psutil.virtual_memory().percent
            
            with lock:
                snap = {s: frame_dict.get(s) for s in camera_sources}
                counts = {s: frame_count_dict.get(s, 0) for s in camera_sources}
                
            processed = []
            display_frame = np.zeros((sh, sw, 3), dtype=np.uint8)
            button_regions.clear()
            
            if not camera_sources:
                cv2.putText(display_frame, f">> SELECTED ZONE [{current_node}] HAS NO ACTIVE FEEDS", (sw//2 - 400, sh//2), 1, 1.5, HUD_RED, 2)

            else:
                processed = [annotate_frame(snap[s], camera_config[s], counts[s], snap[s] is not None, (320, 240), state["ai_mode"], ram_u) for s in camera_sources if s in camera_config]

            # ==========================================================
            # STEP 2: PRIMARY GRID MATRIX & FULL-SCREEN LAYOUT CHANGER
            # ==========================================================
            if state.get("primary_fullscreen_cam") is None:
                # ------------------------------------------------------
                # SCENARIO A: Render Multi-Grid with Individual LOCK Buttons
                # ------------------------------------------------------
                cols = 3 if len(processed) > 4 else 2
                rows = int(math.ceil(len(processed) / max(cols, 1)))
                if rows == 0: rows = 1
                
                if processed:
                    while len(processed) < (rows * cols):
                        processed.append(np.zeros((240, 320, 3), dtype=np.uint8))
                    
                    # Paint an absolute 'LOCK' target marker block onto every visible camera tile frame
                    for idx, s in enumerate(camera_sources):
                        if idx < len(processed) and s in camera_config:
                            # Render a solid dark tile baseline tray in the lower corner of the quadrant
                            cv2.rectangle(processed[idx], (230, 205), (315, 235), (15, 15, 15), -1)
                            cv2.rectangle(processed[idx], (230, 205), (315, 235), HUD_AMBER, 1)
                            cv2.putText(processed[idx], "LOCK", (245, 224), 1, 1.0, HUD_AMBER, 1)

                    # Join the uniform matrix arrays together into the master grid layout frame
                    grid = np.vstack([np.hstack(processed[i*cols:(i+1)*cols]) for i in range(rows)])
                    display_frame[header_h:sh] = cv2.resize(grid, (sw, sh - header_h))
                    
                    # Compute global screen collision coordinate blocks for the individual LOCK button anchors
                    grid_w = sw // cols
                    grid_h = (sh - header_h) // rows
                    for idx, s in enumerate(camera_sources):
                        if s in camera_config:
                            r_idx = idx // cols
                            c_idx = idx % cols
                            tile_x1 = c_idx * grid_w
                            tile_y1 = header_h + (r_idx * grid_h)
                            
                            # Bind the click recognition map accurately to the lower right corner coordinates whereLOCK text sits
                            button_regions[s] = (
                                tile_x1 + int(grid_w * 0.70), 
                                tile_y1 + int(grid_h * 0.82), 
                                tile_x1 + grid_w, 
                                tile_y1 + grid_h
                            )
                    
                    # Keep workspace node zone selection buttons operational along the bottom dashboard layer
                    available_zones = ["192.168.137.10", "192.168.137.24", "192.168.137.85"]
                    for index, zone_ip in enumerate(available_zones):
                        zx1 = 20 + (index * 130)
                        zy1 = sh - 45
                        button_regions[zone_ip] = (zx1, zy1, zx1 + 120, zy1 + 35)
                        
                        is_current = (state["target_node_ip"] == zone_ip)
                        z_color = HUD_AMBER if is_current else HUD_GREEN
                        cv2.rectangle(display_frame, (zx1, zy1), (zx1 + 120, zy1 + 35), z_color, 1)
                        cv2.putText(display_frame, f"ZONE: .{(zone_ip.split('.')[-1])}", (zx1 + 10, zy1 + 22), 1, 0.9, z_color, 1)
            else:
                # ------------------------------------------------------
                # SCENARIO B: Individual Full-Screen Locked Video Mode
                # ------------------------------------------------------
                try:
                    cam_src = state["primary_fullscreen_cam"]
                    if not processed or cam_src not in camera_sources:
                        state["primary_fullscreen_cam"] = None
                    else:
                        idx = camera_sources.index(cam_src)
                        
                        # Extract the active frame buffer slice array
                        base_f = processed[idx]
                        
                        # Run dynamic digital crop modifications safely
                        current_zoom = state.get("zoom_level", 1.0)
                        zoomed_live_frame = apply_digital_zoom(base_f, current_zoom)
                        
                        # Scale the video array to occupy the full screen context
                        display_frame[header_h:sh] = cv2.resize(zoomed_live_frame, (sw, sh - header_h))
                        
                        # --- ACTION HUD COMMAND TRAY (Row of buttons below header bar) ---
                        # Button 1: Return back to grid view [ RETURN ]
                        cv2.rectangle(display_frame, (10, header_h + 15), (140, header_h + 45), (15, 15, 40), -1)
                        cv2.rectangle(display_frame, (10, header_h + 15), (140, header_h + 45), HUD_RED, 1)
                        cv2.putText(display_frame, "<< RETURN", (20, header_h + 34), 1, 0.9, HUD_RED, 1)
                        
                        # Button 2: Zoom factor multiplier increment [ ZOOM + ]
                        button_regions["ZOOM_IN"] = (150, header_h + 15, 250, header_h + 45)
                        cv2.rectangle(display_frame, (150, header_h + 15), (250, header_h + 45), (20, 35, 20), -1)
                        cv2.rectangle(display_frame, (150, header_h + 15), (250, header_h + 45), HUD_AMBER, 1)
                        cv2.putText(display_frame, "ZOOM +", (165, header_h + 34), 1, 0.9, HUD_AMBER, 1)
                        
                        # Button 3: Zoom factor multiplier decrement [ ZOOM - ]
                        button_regions["ZOOM_OUT"] = (260, header_h + 15, 360, header_h + 45)
                        cv2.rectangle(display_frame, (260, header_h + 15), (360, header_h + 45), (20, 35, 20), -1)
                        cv2.rectangle(display_frame, (260, header_h + 15), (360, header_h + 45), HUD_AMBER, 1)
                        cv2.putText(display_frame, "ZOOM -", (275, header_h + 34), 1, 0.9, HUD_AMBER, 1)
                        
                        # Button 4: Save image snapshot to local storage [ CAPTURE ]
                        button_regions["CAPTURE"] = (370, header_h + 15, 480, header_h + 45)
                        cv2.rectangle(display_frame, (370, header_h + 15), (480, header_h + 45), (45, 30, 15), -1)
                        cv2.rectangle(display_frame, (370, header_h + 15), (480, header_h + 45), HUD_GREEN, 1)
                        cv2.putText(display_frame, "[CAPTURE]", (385, header_h + 34), 1, 0.9, HUD_GREEN, 1)
                        
                        # Dynamic textual Zoom multiplier display readout label
                        cv2.putText(display_frame, f"MAG: x{current_zoom:.1f}", (500, header_h + 34), 1, 1.0, HUD_GREEN, 1)

                        # Thread-safe async snapshot writer uses active zoomed matrix copy
                        if state.get("capture_trigger"):
                            if not os.path.exists("captures"): 
                                os.makedirs("captures")
                            snapshot_data = zoomed_live_frame.copy()
                            threading.Thread(
                                target=lambda img=snapshot_data: cv2.imwrite(f"captures/CAP_{datetime.now().strftime('%H%M%S')}.jpg", img), 
                                daemon=True
                            ).start()
                            state["capture_trigger"] = False
                except Exception:
                    state["primary_fullscreen_cam"] = None
            # --- Header Elements Layout ---
            cv2.rectangle(display_frame, (0, 0), (sw, header_h), (10, 12, 10), -1)
            cv2.line(display_frame, (0, header_h), (sw, header_h), HUD_GREEN, 2)
            
            logo_w, logo_h, logo_y, logo_x = 65, 65, (header_h - 65) // 2, 20
            logo_loaded = False
            if os.path.exists("NDA_LOGO.jpg"):
                try:
                    logo_img = cv2.imread("NDA_LOGO.jpg", cv2.IMREAD_UNCHANGED)
                    if logo_img is not None and logo_img.size > 0:
                        logo_resized = cv2.resize(logo_img, (logo_w, logo_h))
                        display_frame[logo_y:logo_y+logo_h, logo_x:logo_x+logo_w] = logo_resized[:, :, :3]
                        logo_loaded = True
                except Exception:
                    pass
                    
            title = "NIGERIAN DEFENCE ACADEMY"
            cv2.putText(display_frame, title, (480, 40), 5, 2.3, HUD_RED, 4)
            
            subtitle = "AI-enabled boundless surveillance & security system"
            cv2.putText(display_frame, subtitle, (480, 70), cv2.FONT_HERSHEY_TRIPLEX, 0.7, HUD_GREEN, 1)
            
            s_info = f"SERIAL: {state['com_port']} | DATA: {str(state['serial_data'])}"
            cv2.putText(display_frame, s_info, (485, 85), 1, 0.6, HUD_AMBER if state['com_connected'] else HUD_RED, 1)
            
            btn_w, btn_h = 110, 20
            start_x1 = logo_x + logo_w + 20 if logo_loaded else 20
            
            button_regions["AI_TOGGLE"] = (start_x1, 15, start_x1 + btn_w, 15 + btn_h)
            cv2.rectangle(display_frame, (start_x1, 15), (start_x1 + btn_w, 15 + btn_h), HUD_GREEN, 1)
            cv2.putText(display_frame, f"AI: {'ARM' if state['ai_mode'] else 'SAFE'}", (start_x1 + 10, 30), 1, 0.7, HUD_GREEN, 1)
            
            button_regions["SCAN_LINES"] = (start_x1, 45, start_x1 + btn_w, 45 + btn_h)
            cv2.rectangle(display_frame, (start_x1, 45), (start_x1 + btn_w, 45 + btn_h), HUD_AMBER, 1)
            cv2.putText(display_frame, f"GRID: {'ON' if state['show_grid'] else 'OFF'}", (start_x1 + 10, 60), 1, 0.7, HUD_AMBER, 1)
            
            start_x2 = start_x1 + btn_w + 15
            button_regions["MAP_POP"] = (start_x2, 15, start_x2 + btn_w, 15 + btn_h)
            cv2.rectangle(display_frame, (start_x2, 15), (start_x2 + btn_w, 15 + btn_h), HUD_GREEN, 1)
            cv2.putText(display_frame, "SENSOR", (start_x2 + 10, 30), 1, 0.7, HUD_GREEN, 1)
            
            p_col = HUD_RED if not state["purge_confirm"] else (0, 0, 255)
            button_regions["PURGE_LOGS"] = (start_x2, 45, start_x2 + btn_w, 45 + btn_h)
            cv2.rectangle(display_frame, (start_x2, 45), (start_x2 + btn_w, 45 + btn_h), p_col, 1)
            cv2.putText(display_frame, "PURGE", (start_x2 + 10, 60), 1, 0.7, p_col, 1)
            
            start_x3 = start_x2 + btn_w + 15
            button_regions["CONTROL_POP"] = (start_x3, 15, start_x3 + btn_w, 15 + btn_h)
            cv2.rectangle(display_frame, (start_x3, 15), (start_x3 + btn_w, 15 + btn_h), HUD_GREEN, 1)
            cv2.putText(display_frame, "CONTROL", (start_x3 + 10, 30), 1, 0.7, HUD_GREEN, 1)
            
                   # --- Continue Button Region Allocations & System Resource HUD ---
            button_regions["MAP_TOGGLE"] = (start_x3, 45, start_x3 + btn_w, 45 + btn_h)
            cv2.rectangle(display_frame, (start_x3, 45), (start_x3 + btn_w, 45 + btn_h), HUD_GREEN, 1)
            cv2.putText(display_frame, "MAP", (start_x3 + 10, 60), 1, 0.7, HUD_GREEN, 1)

            cv2.putText(display_frame, f"CPU {cpu_u}%", (sw - 390, 92), 1, 0.6, HUD_GREEN, 1)
            cv2.rectangle(display_frame, (sw - 340, 82), (sw - 210, 94), (20, 40, 20), 1)
            cv2.rectangle(display_frame, (sw - 340, 82), (sw - 340 + int(1.3 * cpu_u), 94), HUD_GREEN, -1)
            
            cv2.putText(display_frame, f"RAM {ram_u}%", (sw - 390, 62), 1, 0.6, HUD_GREEN, 1)
            cv2.rectangle(display_frame, (sw - 340, 52), (sw - 210, 64), (20, 40, 20), 1)
            cv2.rectangle(display_frame, (sw - 340, 52), (sw - 340 + int(1.3 * ram_u), 64), HUD_AMBER, -1)
            
            rx1, ex1 = sw - 190, sw - 100
            button_regions["RECONNECT"] = (rx1, 15, rx1 + 80, 65)
            cv2.rectangle(display_frame, (rx1, 15), (rx1 + 80, 65), HUD_AMBER, 1)
            cv2.putText(display_frame, "REINIT", (rx1 + 14, 38), 1, 0.7, HUD_AMBER, 1)
            cv2.putText(display_frame, "SYSTEM", (rx1 + 14, 53), 1, 0.7, HUD_AMBER, 1)
            
            button_regions["EXIT"] = (ex1, 15, ex1 + 80, 65)
            cv2.rectangle(display_frame, (ex1, 15), (ex1 + 80, 65), HUD_RED, 1)
            cv2.putText(display_frame, "SHUTDOWN", (ex1 + 8, 43), 1, 0.6, HUD_RED, 1)

            # --- System Toast Notification Management ---
            if state["toast_msg"]:
                (tw, th), _ = cv2.getTextSize(state["toast_msg"], 1, 1.2, 2)
                tx, ty = sw // 2 - tw // 2, sh - 50
                cv2.rectangle(display_frame, (tx - 15, ty - 25), (tx + tw + 15, ty + 10), (0, 0, 0), -1)
                cv2.rectangle(display_frame, (tx - 15, ty - 25), (tx + tw + 15, ty + 10), HUD_AMBER, 1)
                cv2.putText(display_frame, state["toast_msg"], (tx, ty), 1, 1.2, HUD_AMBER, 2)

            # ==========================================================
            # 1. SENSOR NODE POP-UP WINDOW LIFECYCLE
            # ==========================================================
            if state["show_map"]:
                try:
                    import sensor_node
                    sensor_img = sensor_node.draw_tactical_map(state)
                except ImportError:
                    sensor_img = np.full((600, 600, 3), (10, 15, 10), dtype=np.uint8)
                if not sensor_window_initialized:
                    cv2.namedWindow("sensor_node", cv2.WINDOW_NORMAL)
                    cv2.setMouseCallback("sensor_node", sensor_mouse_callback)
                    sensor_window_initialized = True
                cv2.imshow("sensor_node", sensor_img)
                try:
                    current_s_prop = cv2.getWindowProperty("sensor_node", cv2.WND_PROP_FULLSCREEN)
                    if state["map_fs"] and current_s_prop != cv2.WINDOW_FULLSCREEN:
                        cv2.setWindowProperty("sensor_node", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                    elif not state["map_fs"] and current_s_prop == cv2.WINDOW_FULLSCREEN:
                        cv2.setWindowProperty("sensor_node", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                except cv2.error: 
                    pass
            else:
                if sensor_window_initialized:
                    try: 
                        cv2.destroyWindow("sensor_node")
                    except Exception: 
                        pass
                    sensor_window_initialized = False

            # ==========================================================
            # 2. MAP NODE POP-UP WINDOW LIFECYCLE
            # ==========================================================
            if state["show_map_window"]:
                try:
                    import map as map_module
                    map_img = map_module.draw_standalone_map(state)
                except ImportError:
                    map_img = np.full((600, 600, 3), (10, 15, 10), dtype=np.uint8)
                if not map_window_initialized:
                    cv2.namedWindow("map_node", cv2.WINDOW_NORMAL)
                    cv2.setMouseCallback("map_node", map_mouse_callback)
                    map_window_initialized = True
                cv2.imshow("map_node", map_img)
            else:
                if map_window_initialized:
                    try: 
                        cv2.destroyWindow("map_node")
                    except Exception: 
                        pass
                    map_window_initialized = False

            # ==========================================================
            # 3. CONTROL NODE POP-UP WINDOW LIFECYCLE
            # ==========================================================
            if state["show_control"]:
                try:
                    import control_node
                    control_img = control_node.draw_control_node(state)
                except ImportError:
                    control_img = np.full((400, 400, 3), (20, 20, 20), dtype=np.uint8)
                    cv2.putText(control_img, "CONTROL MODULE", (50, 200), 1, 1.2, HUD_GREEN, 2)
                
                if not control_window_initialized:
                    cv2.namedWindow("control_node", cv2.WINDOW_NORMAL)
                    cv2.setMouseCallback("control_node", control_mouse_callback)
                    control_window_initialized = True
                
                cv2.imshow("control_node", control_img)
                
                try:
                    current_c_prop = cv2.getWindowProperty("control_node", cv2.WND_PROP_FULLSCREEN)
                    if state["control_fs"] and current_c_prop != cv2.WINDOW_FULLSCREEN:
                        cv2.setWindowProperty("control_node", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                    elif not state["control_fs"] and current_c_prop == cv2.WINDOW_FULLSCREEN:
                        cv2.setWindowProperty("control_node", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                except cv2.error: 
                    pass
            else:
                if control_window_initialized:
                    try: 
                        cv2.destroyWindow("control_node")
                    except Exception: 
                        pass
                    control_window_initialized = False
                    
            # --- Display Master Surveillance Frame Matrix ---
            cv2.imshow("Surveillance", display_frame)
            # ==========================================================
                         # ==========================================================
            # DYNAMIC MULTI-ZONE WINDOW LIFE-CYCLE ENGINE (CORRECTED CANVAS ONLY)
            # ==========================================================
            # 1. Clean up windows queued for termination cleanly
            while state["zone_windows_to_close"]:
                dead_win = state["zone_windows_to_close"].pop(0)
                try:
                    # Explicitly unbind window handle to prevent frozen UI frames
                    cv2.destroyWindow(dead_win)
                except Exception:
                    pass
            
            # Pump event cycles to let the OS release window resources safely
            for _ in range(3): cv2.waitKey(1)

            # 2. Render and manage active standalone zone windows
            for zone_ip, z_data in list(state["active_zone_windows"].items()):
                win_title = z_data["window_name"]
                z_sources = z_data["cam_sources"]
                z_config = z_data["config"]
                
                if win_title in state["zone_windows_to_close"] or zone_ip not in state["active_zone_windows"]:
                    continue

                if not z_data["initialized"]:
                    try: cv2.destroyWindow(win_title)
                    except Exception: pass
                    
                    # WINDOW_GUI_EXPANDED strips away the OS's native title bar and close button.
                    # This eliminates the duplicate button issue entirely.
                    cv2.namedWindow(win_title, cv2.WINDOW_GUI_EXPANDED)
                    cv2.resizeWindow(win_title, 640, 480)
                    
                    # CUSTOM CLOSURE HANDLER: Tracks absolute local pixel dimensions 
                    # completely isolated from physical desktop monitor offsets
                    def make_zone_close_handler(z_ip=zone_ip, w_name=win_title):
                        def sub_callback(event, x, y, flags, param):
                            if event == cv2.EVENT_LBUTTONDOWN:
                                # We enforce a standard 640x480 canvas resolution.
                                # The red close box is pinned locally from X=590 to 640 and Y=0 to 35.
                                if 590 <= x <= 640 and 0 <= y <= 35:
                                    if w_name not in state["zone_windows_to_close"]:
                                        state["zone_windows_to_close"].append(w_name)
                                    if z_ip in state["active_zone_windows"]:
                                        del state["active_zone_windows"][z_ip]
                        return sub_callback
                        
                    cv2.setMouseCallback(win_title, make_zone_close_handler())
                    z_data["initialized"] = True

                # Process and combine frames specifically allocated to this zone target
                z_processed = []
                with lock:
                    for src in z_sources:
                        s_frame = frame_dict.get(src)
                        s_count = frame_count_dict.get(src, 0)
                        annotated = annotate_frame(s_frame, z_config[src], s_count, s_frame is not None, (320, 240), state["ai_mode"], ram_u)
                        z_processed.append(annotated)

                # Assemble the layout matrix grid canvas for this individual zone pop-up window
                if z_processed:
                    z_cols = 2 if len(z_processed) <= 4 else 3
                    z_rows = int(math.ceil(len(z_processed) / max(z_cols, 1)))
                    while len(z_processed) < (z_rows * z_cols):
                        z_processed.append(np.zeros((240, 320, 3), dtype=np.uint8))
                    
                    z_grid = np.vstack([np.hstack(z_processed[i*z_cols:(i+1)*z_cols]) for i in range(z_rows)])
                    z_display = cv2.resize(z_grid, (640, 480))
                    
                    # Draw a distinct tactical top banner containing the close button
                    cv2.rectangle(z_display, (0, 0), (640, 35), (10, 15, 10), -1)
                    cv2.line(z_display, (0, 35), (640, 35), HUD_GREEN, 1)
                    
                    # Render the explicit [X] Close target marker box inside the local canvas area
                    cv2.rectangle(z_display, (590, 0), (640, 35), (0, 0, 180), -1)
                    cv2.rectangle(z_display, (590, 0), (640, 35), HUD_RED, 1)
                    cv2.putText(z_display, "X", (608, 24), 1, 1.3, (255, 255, 255), 2)
                    
                    # Status text
                    cv2.putText(z_display, f"ZONE CONTROL FEED: {zone_ip}", (15, 23), 1, 0.9, HUD_GREEN, 1)
                    
                    try:
                        cv2.imshow(win_title, z_display)
                    except Exception:
                        pass




            
            
            # --- Hardware Interception Keyboard Shortcuts ---
            keycode = cv2.waitKey(1) & 0xFF
            if keycode == 27: 
                state["running"] = False
            elif keycode in [ord('f'), ord('F')]:
                if state["show_map"]: 
                    state["map_fs"] = not state["map_fs"]
            elif keycode in [ord('c'), ord('C')]:
                if state["show_control"]: 
                    state["control_fs"] = not state["control_fs"]

        # ==========================================================
        # TEARDOWN PHASE (Executes ONLY when breaking out to switch nodes)
        # ==========================================================
        stop_event.set()
        time.sleep(0.3)  # Non-blocking soft delay context swap handoff

    # ==========================================================
    # ABSOLUTE TERMINATION SYSTEM SWEEP
    # ==========================================================
    try: 
        cv2.destroyWindow("sensor_node")
    except Exception: 
        pass
    try: 
        cv2.destroyWindow("map_node")
    except Exception: 
        pass
    try: 
        cv2.destroyWindow("control_node")
    except Exception: 
        pass
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
