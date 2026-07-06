"""
main.py

Webots e-puck controller for an 8x8 path-finding grid.

Design intent:
- Use the robot's real Webots pose as the source of truth for map position.
- Keep mapping conservative but not blind.
- Use proximity sensors for reactive safety and obstacle discovery.
- Replan with the selected algorithm whenever a new blocked cell is confirmed.
- Keep logging readable enough to debug mapping, sensors and driving behaviour.
"""

from algorithms.astar import AStarAlgorithm
from algorithms.wavefront import WavefrontAlgorithm
from controller import Supervisor  # pyright: ignore[reportMissingImports]


# ----------------------------------------------------
# Algorithm selection
# ----------------------------------------------------

ALGORITHM_NAME = "astar"

ALGORITHMS = {
    "astar": AStarAlgorithm,
    "wavefront": WavefrontAlgorithm,
}


# ----------------------------------------------------
# Grid / world configuration
# ----------------------------------------------------

GRID_ROWS = 8
GRID_COLS = 8
ARENA_SIZE_METRES = 1.0
CELL_SIZE_METRES = ARENA_SIZE_METRES / GRID_ROWS
ARENA_MIN = -ARENA_SIZE_METRES / 2.0
ARENA_MAX = ARENA_SIZE_METRES / 2.0

# This project world is laid out on Webots x/y, with z as height.
# If the arena is changed to x/z later, set this to 2 and "z".
WEBOTS_DEPTH_AXIS_INDEX = 1
WEBOTS_DEPTH_AXIS_NAME = "y"

START_CELL = (7, 0)
FINISH_CELL = (0, 0)

UNKNOWN = "?"
FREE = "0"
OBSTACLE = "1"

DIRECTION_OFFSETS = {
    "N": (-1, 0),
    "E": (0, 1),
    "S": (1, 0),
    "W": (0, -1),
}

HEADING_SYMBOLS = {
    "N": "^",
    "E": ">",
    "S": "v",
    "W": "<",
}


# ----------------------------------------------------
# e-puck sensor configuration
# ----------------------------------------------------

FRONT_SENSOR_IDS = (0, 7)
RIGHT_SENSOR_IDS = (1, 2)
LEFT_SENSOR_IDS = (5, 6)
BACK_SENSOR_IDS = (3, 4)

# Reactive safety can be sensitive because it is temporary.
REACTIVE_OBSTACLE_THRESHOLD = 120.0

# Mapping is permanent, so keep it a little stricter.
# If mapping still misses blocks, reduce MAPPING_FRONT_THRESHOLD to 130-150.
MAPPING_FRONT_THRESHOLD = 150.0
MAPPING_CONFIRMATION_STEPS = 3


# ----------------------------------------------------
# Motion and logging configuration
# ----------------------------------------------------

FORWARD_SPEED = 3.0
TURN_SPEED = 2.0
REVERSE_SPEED = -2.0
HEADING_UPDATE_MARGIN = 0.12
LOG_EVERY_STEPS = 50

# If True, the controller will override the planner when the front sensors see
# a physical obstacle directly ahead. This prevents the e-puck driving into a
# wall while the map catches up.
SAFETY_OVERRIDE_ENABLED = True


# ----------------------------------------------------
# Grid helpers
# ----------------------------------------------------


def create_unknown_grid():
    return [[UNKNOWN for _ in range(GRID_COLS)] for _ in range(GRID_ROWS)]


def clamp(value, minimum, maximum):
    return max(minimum, min(value, maximum))


def is_inside_grid(cell):
    row, col = cell
    return 0 <= row < GRID_ROWS and 0 <= col < GRID_COLS


def cell_in_direction(cell, heading):
    row, col = cell
    row_offset, col_offset = DIRECTION_OFFSETS[heading]
    return row + row_offset, col + col_offset


def turn_left(heading):
    headings = ["N", "W", "S", "E"]
    return headings[(headings.index(heading) + 1) % len(headings)]


def turn_right(heading):
    headings = ["N", "E", "S", "W"]
    return headings[(headings.index(heading) + 1) % len(headings)]


def turn_back(heading):
    return turn_right(turn_right(heading))


def world_position_to_grid(position):
    """Convert the Webots ground-plane x/depth position into grid row/column."""

    world_x = position[0]
    world_depth = position[WEBOTS_DEPTH_AXIS_INDEX]

    col = int((world_x - ARENA_MIN) / CELL_SIZE_METRES)
    row = int((ARENA_MAX - world_depth) / CELL_SIZE_METRES)

    return (
        clamp(row, 0, GRID_ROWS - 1),
        clamp(col, 0, GRID_COLS - 1),
    )


def grid_cell_to_world_position(cell):
    """
    Convert a grid cell back into the centre of that cell in Webots
    world coordinates.
    """

    row, col = cell

    world_x = ARENA_MIN + (col + 0.5) * CELL_SIZE_METRES
    world_depth = ARENA_MAX - (row + 0.5) * CELL_SIZE_METRES

    return world_x, world_depth

def orientation_to_heading(orientation, previous_heading):
    """Convert Webots orientation into a stable cardinal grid heading."""

    forward_x = orientation[0]
    forward_depth = orientation[WEBOTS_DEPTH_AXIS_INDEX * 3]

    x_strength = abs(forward_x)
    depth_strength = abs(forward_depth)

    # When the e-puck is between cardinal directions during a turn, keep the
    # previous heading rather than flickering between N/E/S/W.
    if abs(x_strength - depth_strength) < HEADING_UPDATE_MARGIN:
        return previous_heading

    if x_strength > depth_strength:
        return "E" if forward_x >= 0.0 else "W"

    return "N" if forward_depth >= 0.0 else "S"


# ----------------------------------------------------
# Robot wrapper
# ----------------------------------------------------


class PathFindingRobot(Supervisor):
    """Small wrapper around the Webots e-puck."""

    def __init__(self):
        super().__init__()

        self.robot_node = self.getSelf()
        if self.robot_node is None:
            raise RuntimeError("Set the e-puck supervisor field to TRUE.")

        self.timestep = int(self.getBasicTimeStep())
        self.finish_cell = FINISH_CELL

        self.left_motor = self.getDevice("left wheel motor")
        self.right_motor = self.getDevice("right wheel motor")
        self.left_motor.setPosition(float("inf"))
        self.right_motor.setPosition(float("inf"))

        self.last_left_speed = 0.0
        self.last_right_speed = 0.0
        self.set_wheel_speeds(0.0, 0.0)

        self.distance_sensors = []
        for sensor_index in range(8):
            sensor = self.getDevice(f"ps{sensor_index}")
            sensor.enable(self.timestep)
            self.distance_sensors.append(sensor)

        self.left_encoder = self.getDevice("left wheel sensor")
        self.right_encoder = self.getDevice("right wheel sensor")
        self.left_encoder.enable(self.timestep)
        self.right_encoder.enable(self.timestep)

        self.webots_position = self.robot_node.getPosition()
        self.grid_position = START_CELL
        self.heading = "N"
        self.update_pose()

        self.known_map = create_unknown_grid()
        self.visited_cells = set()
        self.pending_obstacle_counts = {}

        self.mark_current_cell_free()
        self.mark_cell(FINISH_CELL, "F", overwrite_blocked=True)

    # ----------------------------------------------------
    # Pose and sensors
    # ----------------------------------------------------

    def update_pose(self):
        self.webots_position = self.robot_node.getPosition()
        self.grid_position = world_position_to_grid(self.webots_position)
        self.heading = orientation_to_heading(
            self.robot_node.getOrientation(),
            previous_heading=self.heading,
        )

    def read_distance_sensors(self):
        return [sensor.getValue() for sensor in self.distance_sensors]

    def read_encoders(self):
        return self.left_encoder.getValue(), self.right_encoder.getValue()

    def sensor_group_blocked(self, sensor_values, sensor_ids, threshold):
        return any(sensor_values[sensor_id] > threshold for sensor_id in sensor_ids)

    def get_reactive_obstacles(self, sensor_values):
        """Return obstacle flags used for temporary driving safety."""

        return {
            "front": self.sensor_group_blocked(
                sensor_values,
                FRONT_SENSOR_IDS,
                REACTIVE_OBSTACLE_THRESHOLD,
            ),
            "right": self.sensor_group_blocked(
                sensor_values,
                RIGHT_SENSOR_IDS,
                REACTIVE_OBSTACLE_THRESHOLD,
            ),
            "left": self.sensor_group_blocked(
                sensor_values,
                LEFT_SENSOR_IDS,
                REACTIVE_OBSTACLE_THRESHOLD,
            ),
            "back": self.sensor_group_blocked(
                sensor_values,
                BACK_SENSOR_IDS,
                REACTIVE_OBSTACLE_THRESHOLD,
            ),
        }

    def get_mapping_detections(self, sensor_values):
        """Return directional detections used for permanent map updates.

        This maps all four directions, but only after repeated detections of the
        same neighbouring cell. That is more robust than instantly marking a
        cell as blocked from one noisy sensor reading.
        """

        return {
            "front": self.sensor_group_blocked(
                sensor_values,
                FRONT_SENSOR_IDS,
                MAPPING_FRONT_THRESHOLD,
            ),
            "right": self.sensor_group_blocked(
                sensor_values,
                RIGHT_SENSOR_IDS,
                MAPPING_FRONT_THRESHOLD,
            ),
            "left": self.sensor_group_blocked(
                sensor_values,
                LEFT_SENSOR_IDS,
                MAPPING_FRONT_THRESHOLD,
            ),
            "back": self.sensor_group_blocked(
                sensor_values,
                BACK_SENSOR_IDS,
                MAPPING_FRONT_THRESHOLD,
            ),
        }

    # ----------------------------------------------------
    # Mapping
    # ----------------------------------------------------

    def mark_cell(self, cell, value, overwrite_blocked=False):
        if not is_inside_grid(cell):
            return False

        row, col = cell
        current_value = self.known_map[row][col]

        if current_value == OBSTACLE and value == FREE and not overwrite_blocked:
            return False

        if current_value == value:
            return False

        self.known_map[row][col] = value
        return True

    def mark_current_cell_free(self):
        self.mark_cell(self.grid_position, FREE, overwrite_blocked=True)
        self.visited_cells.add(self.grid_position)

    def mark_obstacle_cell(self, cell):
        if not is_inside_grid(cell):
            return False

        if cell == self.grid_position or cell == FINISH_CELL:
            return False

        return self.mark_cell(cell, OBSTACLE)

    def blocked_cells(self):
        """Return every blocked cell currently saved in the known map."""

        cells = []

        for row in range(GRID_ROWS):
            for col in range(GRID_COLS):
                if self.known_map[row][col] == OBSTACLE:
                    cells.append((row, col))

        return cells

    def path_uses_blocked_cell(self, path):
        """Return True if the active path still includes a saved obstacle."""

        for cell in path:
            if not is_inside_grid(cell):
                continue

            row, col = cell
            if self.known_map[row][col] == OBSTACLE:
                return True

        return False

    def neighbour_cells(self):
        return {
            "front": cell_in_direction(self.grid_position, self.heading),
            "right": cell_in_direction(self.grid_position, turn_right(self.heading)),
            "left": cell_in_direction(self.grid_position, turn_left(self.heading)),
            "back": cell_in_direction(self.grid_position, turn_back(self.heading)),
        }

    def update_map(self, sensor_values):
        """Update known map and return newly confirmed blocked cells."""

        self.mark_current_cell_free()
        self.mark_cell(FINISH_CELL, "F", overwrite_blocked=True)

        mapping_detections = self.get_mapping_detections(sensor_values)
        neighbours = self.neighbour_cells()
        newly_blocked = []

        # Keep pending counts only for cells currently detected. This avoids old
        # stale counts eventually becoming obstacles long after the robot moved.
        currently_detected_cells = set()

        for direction, detected in mapping_detections.items():
            cell = neighbours[direction]

            if not is_inside_grid(cell):
                continue

            if not detected:
                continue

            currently_detected_cells.add(cell)
            self.pending_obstacle_counts[cell] = self.pending_obstacle_counts.get(cell, 0) + 1

            if self.pending_obstacle_counts[cell] >= MAPPING_CONFIRMATION_STEPS:
                if self.mark_obstacle_cell(cell):
                    newly_blocked.append(cell)

        for pending_cell in list(self.pending_obstacle_counts):
            if pending_cell not in currently_detected_cells:
                self.pending_obstacle_counts.pop(pending_cell, None)

        return newly_blocked

    # ----------------------------------------------------
    # Movement
    # ----------------------------------------------------

    def set_wheel_speeds(self, left_speed, right_speed):
        self.last_left_speed = left_speed
        self.last_right_speed = right_speed
        self.left_motor.setVelocity(left_speed)
        self.right_motor.setVelocity(right_speed)

    def get_reactive_wheel_speeds(self, obstacles):
        """Simple obstacle avoidance used when planner output is unsafe."""

        if obstacles["front"]:
            if not obstacles["right"]:
                return TURN_SPEED, -TURN_SPEED
            if not obstacles["left"]:
                return -TURN_SPEED, TURN_SPEED
            return REVERSE_SPEED, REVERSE_SPEED

        return FORWARD_SPEED, FORWARD_SPEED

    # ----------------------------------------------------
    # Logging
    # ----------------------------------------------------

    def print_debug(self, step_count, sensor_values, obstacles, path, newly_blocked=None):
        print("\n" + "=" * 60, flush=True)
        print(f"Step: {step_count}", flush=True)
        print(
            "Raw sensors: "
            + ", ".join(f"ps{i}={value:.1f}" for i, value in enumerate(sensor_values)),
            flush=True,
        )
        print(
            "Reactive obstacles: "
            f"front={obstacles['front']} | right={obstacles['right']} | "
            f"left={obstacles['left']} | back={obstacles['back']}",
            flush=True,
        )
        print(
            f"Pose: x={self.webots_position[0]:.3f}, "
            f"{WEBOTS_DEPTH_AXIS_NAME}={self.webots_position[WEBOTS_DEPTH_AXIS_INDEX]:.3f} | "
            f"cell={self.grid_position}, heading={self.heading}",
            flush=True,
        )
        print(
            f"Visited={len(self.visited_cells)} | pending={self.pending_obstacle_counts} | "
            f"newly_blocked={newly_blocked or []}",
            flush=True,
        )
        print(
            f"Saved blocked cells={self.blocked_cells()}",
            flush=True,
        )
        print(f"Active path: {path}", flush=True)
        self.print_map()

    def print_map(self):
        print("\n" + "-" * ((GRID_COLS * 2) + 3), flush=True)

        for row_index, row in enumerate(self.known_map):
            rendered_row = "| "
            for col_index, value in enumerate(row):
                if (row_index, col_index) == self.grid_position:
                    rendered_row += HEADING_SYMBOLS[self.heading] + " "
                else:
                    rendered_row += value + " "
            print(rendered_row + "|", flush=True)

        print("-" * ((GRID_COLS * 2) + 3), flush=True)
        target_x, target_depth = grid_cell_to_world_position(self.grid_position)

        print(
            f"Grid centre: x={target_x:.3f}, "
            f"{WEBOTS_DEPTH_AXIS_NAME}={target_depth:.3f}",
            flush=True,
        )

        print(
            f"Position error: "
            f"dx={self.webots_position[0]-target_x:.3f}, "
            f"d{WEBOTS_DEPTH_AXIS_NAME}="
            f"{self.webots_position[WEBOTS_DEPTH_AXIS_INDEX]-target_depth:.3f}",
            flush=True,
        )
        print(f"Saved blocked cells: {self.blocked_cells()}", flush=True)

        


# ----------------------------------------------------
# Controller loop
# ----------------------------------------------------


def main():
    robot = PathFindingRobot()
    algorithm_class = ALGORITHMS.get(ALGORITHM_NAME)

    if algorithm_class is None:
        available_algorithms = ", ".join(sorted(ALGORITHMS))
        raise ValueError(
            f"Unknown algorithm '{ALGORITHM_NAME}'. Choose one of: {available_algorithms}"
        )

    algorithm = algorithm_class()

    print("Robot initialised", flush=True)
    print(f"Algorithm: {algorithm.name}", flush=True)
    print(
        f"Grid: {GRID_ROWS}x{GRID_COLS}, cell={CELL_SIZE_METRES:.3f}m, "
        f"mapping_threshold={MAPPING_FRONT_THRESHOLD}, "
        f"confirm_steps={MAPPING_CONFIRMATION_STEPS}",
        flush=True,
    )

    current_path = algorithm.plan(
        grid=robot.known_map,
        start=robot.grid_position,
        finish=FINISH_CELL,
    )
    print(f"Initial path: {current_path}", flush=True)
    robot.print_map()

    step_count = 0
    last_plan_cell = robot.grid_position
    last_logged_cell = robot.grid_position

    while robot.step(robot.timestep) != -1:
        step_count += 1

        robot.update_pose()
        sensor_values = robot.read_distance_sensors()
        encoder_values = robot.read_encoders()

        obstacles = robot.get_reactive_obstacles(sensor_values)
        newly_blocked = robot.update_map(sensor_values)

        active_path = getattr(algorithm, "path", current_path)
        robot_left_path = bool(active_path) and robot.grid_position not in active_path
        moved_after_failed_plan = not active_path and robot.grid_position != last_plan_cell
        path_uses_saved_block = robot.path_uses_blocked_cell(active_path)
        needs_replan = (
            bool(newly_blocked)
            or robot_left_path
            or moved_after_failed_plan
            or path_uses_saved_block
        )

        if needs_replan and robot.grid_position != FINISH_CELL:
            # Always pass the persistent known_map. Both planners treat every
            # saved "1" as blocked and plan only through non-blocked cells.
            current_path = algorithm.plan(
                grid=robot.known_map,
                start=robot.grid_position,
                finish=FINISH_CELL,
            )
            last_plan_cell = robot.grid_position
            active_path = getattr(algorithm, "path", current_path)

        algorithm_left_speed, algorithm_right_speed = algorithm.update(
            robot=robot,
            sensor_values=sensor_values,
            encoder_values=encoder_values,
        )

        front_cell = cell_in_direction(robot.grid_position, robot.heading)
        path_points_into_front_obstacle = (
            len(active_path) >= 2
            and active_path[1] == front_cell
            and obstacles["front"]
        )

        if robot.grid_position == FINISH_CELL:
            left_speed, right_speed = 0.0, 0.0
        elif SAFETY_OVERRIDE_ENABLED and path_points_into_front_obstacle:
            left_speed, right_speed = robot.get_reactive_wheel_speeds(obstacles)
        elif algorithm_left_speed == 0.0 and algorithm_right_speed == 0.0:
            left_speed, right_speed = robot.get_reactive_wheel_speeds(obstacles)
        else:
            left_speed, right_speed = algorithm_left_speed, algorithm_right_speed

        robot.set_wheel_speeds(left_speed, right_speed)

        should_log = (
            bool(newly_blocked)
            or robot.grid_position != last_logged_cell
            or step_count % LOG_EVERY_STEPS == 0
        )

        if should_log:
            robot.print_debug(
                step_count=step_count,
                sensor_values=sensor_values,
                obstacles=obstacles,
                path=active_path,
                newly_blocked=newly_blocked,
            )
            last_logged_cell = robot.grid_position


if __name__ == "__main__":
    main()
