import cv2
import numpy as np

# ================= SETTINGS =================
MARKER_MM = 14.0      # Change to 14.0 if using the larger CR2032 cap
BORDER_MM = 1.5       # White quiet-zone border around each black square
NUM_TAGS = 10         # Generates IDs 0 through 29 (DICT_4X4_50)
DPI = 300             # Print resolution
# ============================================

px_per_mm = DPI / 25.4
a4_w, a4_h = int(210 * px_per_mm), int(297 * px_per_mm)
sheet = np.full((a4_h, a4_w), 255, dtype=np.uint8)

aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

marker_px = int(round(MARKER_MM * px_per_mm))
border_px = int(round(BORDER_MM * px_per_mm))
cell_px = marker_px + 2 * border_px
gap_px = int(round(4.0 * px_per_mm))  # Space between tags for cutting

cols = 6
start_x = int(20 * px_per_mm)
start_y = int(20 * px_per_mm)

for marker_id in range(NUM_TAGS):
    row, col = divmod(marker_id, cols)
    x0 = start_x + col * (cell_px + gap_px)
    y0 = start_y + row * (cell_px + gap_px)

    # Generate sharp binary marker image
    tag_img = cv2.aruco.generateImageMarker(aruco_dict, marker_id, marker_px)

    # Draw light gray cut-guide box around the white quiet zone
    cv2.rectangle(sheet, (x0, y0), (x0 + cell_px, y0 + cell_px), 180, 1)

    # Paste marker inside the white border
    sheet[y0 + border_px : y0 + border_px + marker_px,
          x0 + border_px : x0 + border_px + marker_px] = tag_img

    # Label ID below the cut box so you know which bot is which
    cv2.putText(sheet, f"ID {marker_id}", (x0, y0 + cell_px + int(3 * px_per_mm)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, 80, 1, cv2.LINE_AA)

cv2.imwrite("aruco_sheet_A4.png", sheet)
print(f"Saved aruco_sheet_A4.png ({MARKER_MM}x{MARKER_MM} mm tags at {DPI} DPI).")