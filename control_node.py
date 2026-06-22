import cv2
import numpy as np
import socket
import time

# --- HUD COLOR PALETTE ---
HUD_GREEN = (0, 255, 65)
HUD_AMBER = (0, 191, 255)
HUD_RED = (0, 0, 200)
BG_TACTICAL = (15, 18, 15)

# Re-use a single dedicated command socket for button transmissions
cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
control_button_regions = {}

def draw_control_node(state):
    """
    Renders an interactive, futuristic cockpit control dashboard window.
    Features state monitoring readouts and active network control overrides.
    """
    global control_button_regions
    w, h = 500, 500
    c_img = np.full((h, w, 3), BG_TACTICAL, dtype=np.uint8)
    
    # 1. Outer Tech Frame Borders
    cv2.rectangle(c_img, (10, 10), (w - 10, h - 10), HUD_GREEN, 1)
    cv2.line(c_img, (10, 50), (w - 10, 50), HUD_GREEN, 1)
    cv2.putText(c_img, "CRITICAL OVERRIDE SYSTEM DECK", (25, 35), 1, 1.2, HUD_GREEN, 1)
    
    # 2. Live Active Node Connection Stats
    target_node = state.get("target_node_ip", "NONE (IDLE)")
    cv2.putText(c_img, f"TARGET ADDRESS : {target_node}", (25, 80), 1, 0.9, HUD_AMBER, 1)
    
    # Decode the streaming metrics list from your Sender node's Arduino
    raw_metrics = state.get("serial_data", "0.000, 0.000")
    cv2.putText(c_img, f"TELEMETRY STREAM : [ {raw_metrics} ]", (25, 110), 1, 0.9, HUD_GREEN, 1)
    
    # 3. Render Simulated Analog HUD Dial Gauges
    # Uses math angles to convert incoming string data values into moving gauge arms
    try:
        metrics_split = raw_metrics.split(",")
        val_1 = float(metrics_split[0].strip())
    except Exception:
        val_1 = 0.0
        
    dial_center = (120, 220)
    cv2.circle(c_img, dial_center, 60, (30, 45, 30), -1)
    cv2.circle(c_img, dial_center, 60, HUD_GREEN, 1)
    # Map raw value metric data to visual needle rotations 
    needle_angle = (val_1 * 10) % 360
    nx = int(dial_center[0] + 50 * np.cos(np.radians(needle_angle)))
    ny = int(dial_center[1] + 50 * np.sin(np.radians(needle_angle)))
    cv2.line(c_img, dial_center, (nx, ny), HUD_AMBER, 2)
    cv2.putText(c_img, "VECTOR SENSOR", (65, 305), 1, 0.8, HUD_GREEN, 1)

    # 4. Interactive Action Control Buttons Layout
    control_button_regions.clear()
    
    # List array structure containing: (Button_Key, Clear_Text_Label, Coordinate_Box_Tuple, Accent_Color)
    buttons = [
        ("CMD_LED_ON", "ENGAGE NODE LIGHTS (ON)", (260, 160, 470, 210), HUD_GREEN),
        ("CMD_LED_OFF", "KILL NODE LIGHTS (OFF)", (260, 230, 470, 280), HUD_RED),
        ("CMD_ACTUATE", "TRIGGER REMOTE RELAY", (260, 300, 470, 350), HUD_AMBER),
        ("TOGGLE_AI", "CYCLE NODE ALGORITHMS", (30, 380, 470, 440), HUD_AMBER)
    ]
    
    for key, text, box, col in buttons:
        x1, y1, x2, y2 = box
        cv2.rectangle(c_img, (x1, y1), (x2, y2), (20, 30, 20), -1)
        cv2.rectangle(c_img, (x1, y1), (x2, y2), col, 1)
        cv2.putText(c_img, text, (x1 + 15, y1 + 32), 1, 0.8, col, 1)
        control_button_regions[key] = box # Save positions for click routing
        
    return c_img

def handle_control_click(x, y, state):
    """Intercepts mouse clicks on the dashboard window and transmits commands over UDP."""
    global control_button_regions
    for key, (x1, y1, x2, y2) in control_button_regions.items():
        if x1 <= x <= x2 and y1 <= y2:
            target_ip = state.get("target_node_ip")
            
            if key == "TOGGLE_AI":
                state["ai_mode"] = not state["ai_mode"]
                print(f"[HUD OVERRIDE] AI Processing Mode toggled to: {state['ai_mode']}")
                return True
                
            if target_ip:
                # Map button keys to clear custom text command payloads matching your Arduino code parsing logic
                command_payload = ""
                if key == "CMD_LED_ON": command_payload = "LED_HIGH"
                elif key == "CMD_LED_OFF": command_payload = "LED_LOW"
                elif key == "CMD_ACTUATE": command_payload = "RELAY_TRIGGER"
                
                if command_payload:
                    # Enforce the system protocol structure: Wrap text as "SER:[your_command]"
                    network_packet = f"SER:{command_payload}"
                    # Fire it instantly down the pipeline to port 5001 on the Sender node machine
                    cmd_sock.sendto(network_packet.encode('utf-8'), (target_ip, 5001))
                    print(f"[HUD REMOTE OVERRIDE] -> Transmitting command '{command_payload}' to node: {target_ip}")
                    return True
    return False
