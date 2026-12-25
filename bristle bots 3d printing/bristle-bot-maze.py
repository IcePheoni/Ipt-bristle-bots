import os
from build123d import *

# Output directory setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXPORTS_DIR = os.path.join(BASE_DIR, "exports")
os.makedirs(EXPORTS_DIR, exist_ok=True)

# ==================== PARAMETERS ====================
# Printer bed: 250 x 250 x 250 mm (20 mm total margin on bed)
# Bot reference: 20 mm diameter, ~13 mm tall
MAZE_W        = 230.0   # Outer width (X) in mm
MAZE_H        = 180.0   # Outer depth (Y) in mm
WALL_T        = 3.5     # Clean uniform wall thickness in mm
WALL_HEIGHT   = 18.0    # Wall height above floor (Z) in mm (keeps tags visible)
FLOOR_T       = 1.6     # Thin rigid solid floor in mm (use top-surface ironing)

# Doorways (~2.5-2.6x bot diameter: lets bots pass/jostle without instant deadlock)
BAFFLE_GAP    = 52.0    # Opening past each internal divider wall
EXIT_GAP      = 50.0    # Exit opening at top-right

# Internal S-turn divider positions (creates 3 roughly equal chambers)
WALL_1_X      = 78.0    # Attached to BOTTOM -> gap at TOP
WALL_2_X      = 154.0   # Attached to TOP    -> gap at BOTTOM

# 45-degree inner corner bevels (prevents bots permanently wedging in sharp 90° corners)
CORNER_BEVEL  = 10.0
# ====================================================


def add_wall(x0: float, y0: float, x1: float, y1: float, z0: float, z1: float) -> None:
    """Create an axis-aligned rectangular wall/slab from (x0, y0) to (x1, y1)."""
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    cz = 0.5 * (z0 + z1)
    with Locations((cx, cy, cz)):
        Box(abs(x1 - x0), abs(y1 - y0), abs(z1 - z0))


def add_corner_bevel(x_corner: float, y_corner: float, sx: float, sy: float, z0: float, z1: float) -> None:
    """Fill a sharp inner 90° corner with a 45° triangle prism of leg length CORNER_BEVEL."""
    pts = [
        (x_corner, y_corner),
        (x_corner + sx * CORNER_BEVEL, y_corner),
        (x_corner, y_corner + sy * CORNER_BEVEL),
    ]
    with BuildSketch(Plane.XY.offset(z0)) as sk:
        Polygon(*pts, align=None)
    extrude(sk.sketch, amount=z1 - z0)


z_base = FLOOR_T
z_top = FLOOR_T + WALL_HEIGHT

with BuildPart() as maze:
    # 1. Thin solid rigid floor
    add_wall(0.0, 0.0, MAZE_W, MAZE_H, 0.0, FLOOR_T)

    # 2. Outer perimeter walls
    add_wall(0.0, 0.0, MAZE_W, WALL_T, z_base, z_top)                       # Bottom wall
    add_wall(0.0, MAZE_H - WALL_T, MAZE_W, MAZE_H, z_base, z_top)           # Top wall
    add_wall(0.0, 0.0, WALL_T, MAZE_H, z_base, z_top)                       # Left wall
    exit_y0 = MAZE_H - WALL_T - EXIT_GAP
    add_wall(MAZE_W - WALL_T, 0.0, MAZE_W, exit_y0, z_base, z_top)          # Right wall (exit top-right)

    # 3. Clean uniform 3.5 mm S-turn divider walls (3 chambers)
    # Divider 1: attached to BOTTOM, gap at TOP
    w1_top = MAZE_H - WALL_T - BAFFLE_GAP
    add_wall(WALL_1_X - WALL_T / 2, WALL_T, WALL_1_X + WALL_T / 2, w1_top, z_base, z_top)

    # Divider 2: attached to TOP, gap at BOTTOM
    w2_bot = WALL_T + BAFFLE_GAP
    add_wall(WALL_2_X - WALL_T / 2, w2_bot, WALL_2_X + WALL_T / 2, MAZE_H - WALL_T, z_base, z_top)

    # 4. Inner 45° corner bevels at closed corners (reduces permanent corner trapping)
    add_corner_bevel(WALL_T, WALL_T, +1, +1, z_base, z_top)                       # bottom-left
    add_corner_bevel(WALL_T, MAZE_H - WALL_T, +1, -1, z_base, z_top)              # top-left
    add_corner_bevel(MAZE_W - WALL_T, WALL_T, -1, +1, z_base, z_top)              # bottom-right

    # Subtle bevels along divider bases so bots don't park in dead 90° pockets
    add_corner_bevel(WALL_1_X - WALL_T / 2, WALL_T, -1, +1, z_base, z_top)        # W1 left-bottom
    add_corner_bevel(WALL_1_X + WALL_T / 2, WALL_T, +1, +1, z_base, z_top)        # W1 right-bottom
    add_corner_bevel(WALL_2_X - WALL_T / 2, MAZE_H - WALL_T, -1, -1, z_base, z_top) # W2 left-top
    add_corner_bevel(WALL_2_X + WALL_T / 2, MAZE_H - WALL_T, +1, -1, z_base, z_top) # W2 right-top

# Export STL & STEP
stl_path = os.path.join(EXPORTS_DIR, "bristle_maze_v2.stl")
step_path = os.path.join(EXPORTS_DIR, "bristle_maze_v2.step")
export_stl(maze.part, stl_path)
export_step(maze.part, step_path)

print(f"Exported maze v2: {MAZE_W:.0f} x {MAZE_H:.0f} x {z_top:.1f} mm (floor={FLOOR_T:.1f} mm)")
print(f"  STL : {stl_path}")
print(f"  STEP: {step_path}")
print(f"  Bounding box: {maze.part.bounding_box().size}")
