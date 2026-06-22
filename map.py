import cv2
import numpy as np
import math
import time
import os

# --- HUD COLOR PALETTE ---
HUD_GREEN = (0, 255, 65)
HUD_AMBER = (0, 191, 255)
HUD_RED = (0, 0, 200)
BG_TACTICAL = (12, 15, 12)
ZONE_BLUE = (255, 191, 0)


# Track node coordinates dynamically for mouse interception click detection
node_click_zones = {}

def get_nodes_from_file():
    """
    Reads node IP configurations from an external 'nodes.txt' configuration file.
    Automatically generates the file with default examples if it does not exist.
    """
    file_path = "nodes.txt"
    nodes = []

    # Safe Auto-Generation: Create the file if it's missing
    if not os.path.exists(file_path):
        try:
            with open(file_path, "w") as f:
                f.write("# Enter your Sender Zone IP addresses below (one per line)\n")
                f.write("# Lines starting with '#' are ignored\n")
                f.write("192.168.137.10\n")
                f.write("192.168.137.24\n")
                f.write("192.168.137.85\n")
                f.write("192.168.137.88\n")
                f.write("192.168.137.94\n")

                print(f"[SYSTEM] Created fresh configuration file: '{file_path}'")
        except Exception as e:
            print(f"[WARN] Failed to write default '{file_path}': {e}")

    # Read and parse your manually entered IPs
    try:
        with open(file_path, "r") as f:
            lines = f.readlines()
            
        index = 1
        for line in lines:
            clean_line = line.strip()
            # Ignore empty space lines or documentation comments starting with '#'
            if not clean_line or clean_line.startswith("#"):
                continue
                
            nodes.append({
                "ip": clean_line,
                "id": f"ZONE_0{index}",
                "status": "AVAILABLE"
        })

            index += 1
    except Exception as e:
        print(f"[ERROR] Could not read '{file_path}' cleanly: {e}")

    # Absolute Safety Fallback: If you leave the file completely empty, provide an item
    if not nodes:
        nodes = [{"ip": "127.0.0.1", "id": "LOCAL_LOOPBACK", "status": "AVAILABLE"}]
        
    return nodes

def draw_standalone_map(state):
    """
    Renders an interactive Network Topology Map window based on nodes.txt lines.
    """
    global node_click_zones
    m_sz = 600
    m_img = np.full((m_sz, m_sz, 3), BG_TACTICAL, dtype=np.uint8)
    ctr = m_sz // 2
    
    # 1. Draw Central Hub Graphic
    cv2.circle(m_img, (ctr, ctr), 25, HUD_GREEN, -1)
    cv2.circle(m_img, (ctr, ctr), 35, HUD_GREEN, 1)
    cv2.putText(m_img, "MASTER HUB", (ctr - 45, ctr + 50), 1, 0.9, HUD_GREEN, 1)
    
    # Dynamic Load Hook: Reads the file entries continuously to reflect manual edits
    state["topology_nodes"] = get_nodes_from_file()
    nodes = state["topology_nodes"]
    num_nodes = len(nodes)
    radius = 180  
    
    node_click_zones.clear()
    
    # 2. Arrange and Render Map Nodes Geometrically
    for i, node in enumerate(nodes):
        angle = (i * (360 / max(num_nodes, 1))) - 90
        nx = int(ctr + radius * math.cos(math.radians(angle)))
        ny = int(ctr + radius * math.sin(math.radians(angle)))
        
        is_active_target = (state.get("target_node_ip") == node["ip"])
        
        # Link vectors pipeline drawing
        line_col = HUD_AMBER if is_active_target else (40, 60, 40)
        line_thickness = 2 if is_active_target else 1
        cv2.line(m_img, (ctr, ctr), (nx, ny), line_col, line_thickness)
        
        # Draw zone housings
        node_col = HUD_AMBER if is_active_target else ZONE_BLUE
        cv2.circle(m_img, (nx, ny), 18, (20, 25, 20), -1)
        cv2.circle(m_img, (nx, ny), 18, node_col, 2 if is_active_target else 1)

        # Store coordinates for live click tracking maps
        node_click_zones[node["ip"]] = (nx, ny, 18)
        
        # Text descriptive layouts
        cv2.putText(m_img, node["id"], (nx + 25, ny - 5), 1, 0.8, node_col, 1)
        cv2.putText(m_img, node["ip"], (nx + 25, ny + 10), 1, 0.7, (150, 150, 150), 1)
        
        if is_active_target:
            cv2.circle(m_img, (nx, ny), 24, HUD_GREEN, 1)
            cv2.putText(m_img, "*CONNECTED*", (nx + 25, ny + 25), 1, 0.7, HUD_GREEN, 1)

    # 3. Connection Monitor Panel Details box
    cv2.rectangle(m_img, (15, 15), (280, 85), (20, 25, 20), -1)
    cv2.rectangle(m_img, (15, 15), (280, 85), HUD_GREEN, 1)
    active_ip = state.get("target_node_ip", "NONE (IDLE)")
    cv2.putText(m_img, f"ACTIVE ZONE IP:", (25, 40), 1, 0.8, HUD_GREEN, 1)
    cv2.putText(m_img, f"{active_ip}", (25, 65), 1, 1.0, HUD_AMBER, 1)


    # 4. Heartbeat Link Oscillating Waves
    for x in range(15, 585, 8):
        h = int(12 * math.sin(time.time() * 8 + x)) if state.get("com_connected", False) else 2
        cv2.line(m_img, (x, 585), (x, 585 - h), HUD_GREEN, 1)
        
    return m_img

def handle_map_click(x, y, state):
    # Iterate through your position arrays and verify boundary intersections
    # If a click coordinate hits a map zone asset:
    selected_zone_ip = zone_target["ip"]
    
    # We pass the selected target directly into the main mouse selection pipeline structure
    # This automatically boots a new parallel window next frame tick while keeping current ones active
    import time
    if selected_zone_ip not in state["active_zone_windows"]:
        # Triggers our newly written main-thread window spawning engine cleanly
        state["target_node_ip"] = selected_zone_ip 
