from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid


def main() -> None:
    output = Path("output/planning_demo")
    output.mkdir(parents=True, exist_ok=True)
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=18.0, height_m=14.0, resolution_m=0.10,
        origin_x_m=-2.0, origin_y_m=-7.0,
    ))
    # Static planter/curb blocks. Each short observation ray also records the
    # free corridor from the vehicle origin.
    for y_index in range(-42, 43, 3):
        if -8 <= y_index <= 8:
            continue
        grid.update_obstacle((0.0, 0.0), [(5.2, y_index * 0.1)], dynamic=False, label="barrier", score=0.98)
    for x_index in range(65, 101, 3):
        grid.update_obstacle((0.0, 0.0), [(x_index * 0.1, -2.4)], dynamic=False, label="curb", score=0.95)
    grid.update_obstacle((0.0, 0.0), [(3.1, 1.1), (3.1, 1.4)], dynamic=True, label="person", score=0.97)
    # Three cleaning targets of different size/priority.
    for point in [(2.2, -1.1), (2.3, -1.0), (2.1, -1.0)]:
        grid.update_litter([point], label="leaf", score=0.96)
    for point in [(7.0, 2.2), (7.1, 2.2)]:
        grid.update_litter([point], label="plastic", score=0.90)
    grid.update_litter([(9.0, -1.2)], label="paper", score=0.82)
    grid.save(str(output / "grid.npz"))
    grid.render(str(output / "occupancy.png"))
    print(output.resolve())


if __name__ == "__main__":
    main()
