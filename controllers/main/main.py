"""
main.py

Simple Webots e-puck controller for an 8x8 path-finding grid.

The controller is deliberately small:
- read the robot's real Webots pose
- convert pose to a grid cell and heading
- update the known map from confirmed obstacle readings
- replan with the selected algorithm when the map changes
- send wheel speeds from the selected algorithm
"""

from algorithms.astar import AStarAlgorithm
from algorithms.wavefront import WavefrontAlgorithm
from controller import Supervisor  # pyright: ignore[reportMissingImports]


ALGORITHM_NAME = "astar"

ALGORITHMS = {
    "astar": AStarAlgorithm,
    "wavefront": WavefrontAlgorithm,
}

# Grid/world configuration.
GRID_ROWS = 8
GRID_COLS = 8
ARENA_SIZE_METRES = 1.0
CELL_SIZE_METRES = ARENA_SIZE_METRES / GRID_ROWS
ARENA_MIN = -ARENA_SIZE_METRES / 2.0
ARENA_MAX = ARENA_SIZE_METRES / 2.0

# This world is laid out on Webots x/y, with z as height.
# If your arena uses x/z as the floor plane, change this to 2 and "z".
WEBOTS_DEPTH_AXIS_INDEX = 1
WEBOTS_DEPTH_AXIS_NAME = "y"

START_CELL = (7, 0)
FINISH_CELL = (0, 0)
UNKNOWN = "?"
FREE = "0"
OBSTACLE = "1"

# e-puck proximity sensors.
FRONT_SENSOR_IDS = (0, 7)
RIGHT_SENSOR_IDS = (1, 2)
LEFT_SENSOR_IDS = (5, 6)
BACK_SENSOR_IDS = (3, 4)

# Navigation can react to a single nearby reading. Mapping is more conservative
# because false blocked cells are expensive.
OBSTACLE_THRESHOLD = 180.0
MAPPING_BOTH_FRONT_THRESHOLD = 180.0
MAPPING_STRONG_FRONT_THRESHOLD = 300.0
MAPPING_SUPPORT_FRONT_THRESHOLD = 75.0
OBSTACLE_CONFIRMATION_STEPS = 5

FORWARD_SPEED = 3.0
TURN_SPEED = 2.0
REVERSE_SPEED = -2.0
HEADING_UPDATE_MARGIN = 0.15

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


def world_position_to_grid(position):
    """Convert Webots position to grid row/column."""

    world_x = position[0]
    world_depth = position[WEBOTS_DEPTH_AXIS_INDEX]

    col = int((world_x - ARENA_MIN) / CELL_SIZE_METRES)
    row = int((ARENA_MAX - world_depth) / CELL_SIZE_METRES)

    return (
        clamp(row, 0, GRID_ROWS - 1),
        clamp(col, 0, GRID_COLS - 1),
    )


def orientation_to_heading(orientation, previous_heading):
    """Convert orientation matrix to N/E/S/W with a little anti-flicker."""

    forward_x = orientation[0]
    forward_depth = orientation[WEBOTS_DEPTH_AXIS_INDEX * 3]

    if abs(abs(forward_x) - abs(forward_depth)) < HEADING_UPDATE_MARGIN:
        return previous_heading

    if abs(forward_x) > abs(forward_depth):
        return "E" if forward_x >= 0.0 else "W"

    return "N" if forward_depth >= 0.0 else "S"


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
        self.pending_front_cell = None
        self.pending_front_count = 0
        self.mark_cell(self.grid_position, FREE, overwrite_blocked=True)
        self.mark_cell(FINISH_CELL, "F")

    # Pose and sensors

    def update_pose(self):
        self.webots_position = self.robot_node.getPosition()
        self.grid_position = world_position_to_grid(self.webots_position)
        self.heading = orientation_to_heading(
            self.robot_node.getOrientation(),
            self.heading,
        )

    def read_distance_sensors(self):
        return [sensor.getValue() for sensor in self.distance_sensors]

    def read_encoders(self):
        return self.left_encoder.getValue(), self.right_encoder.getValue()

    def sensor_group_blocked(self, sensor_values, sensor_ids):
        return any(sensor_values[sensor_id] > OBSTACLE_THRESHOLD for sensor_id in sensor_ids)

    def front_mapping_blocked(self, sensor_values):
        front_values = [sensor_values[sensor_id] for sensor_id in FRONT_SENSOR_IDS]
        strongest_front = max(front_values)
        weakest_front = min(front_values)

        both_front_sensors_confirm = weakest_front > MAPPING_BOTH_FRONT_THRESHOLD
        strong_front_with_support = (
            strongest_front > MAPPING_STRONG_FRONT_THRESHOLD and
            weakest_front > MAPPING_SUPPORT_FRONT_THRESHOLD
        )

        return both_front_sensors_confirm or strong_front_with_support

    def get_obstacle_summary(self, sensor_values):
        """Return obstacle flags for reactive safety only."""

        return {
            "front": self.sensor_group_blocked(sensor_values, FRONT_SENSOR_IDS),
            "right": self.sensor_group_blocked(sensor_values, RIGHT_SENSOR_IDS),
            "left": self.sensor_group_blocked(sensor_values, LEFT_SENSOR_IDS),
            "back": self.sensor_group_blocked(sensor_values, BACK_SENSOR_IDS),
        }

    # Mapping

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

    def update_map(self, sensor_values):
        """Update the map and return any newly discovered blocked cell."""

        self.mark_cell(self.grid_position, FREE, overwrite_blocked=True)
        self.mark_cell(FINISH_CELL, "F")

        front_cell = cell_in_direction(self.grid_position, self.heading)
        if (
            not is_inside_grid(front_cell) or
            front_cell == self.grid_position or
            front_cell == FINISH_CELL
        ):
            self.pending_front_cell = None
            self.pending_front_count = 0
            return None

        if not self.front_mapping_blocked(sensor_values):
            self.pending_front_cell = None
            self.pending_front_count = 0
            return None

        if self.pending_front_cell == front_cell:
            self.pending_front_count += 1
        else:
            self.pending_front_cell = front_cell
            self.pending_front_count = 1

        if self.pending_front_count < OBSTACLE_CONFIRMATION_STEPS:
            return None

        if self.mark_cell(front_cell, OBSTACLE):
            return front_cell

        return None

    # Movement

    def set_wheel_speeds(self, left_speed, right_speed):
        self.left_motor.setVelocity(left_speed)
        self.right_motor.setVelocity(right_speed)

    def get_reactive_wheel_speeds(self, obstacles):
        """Simple fallback used only if the planner has no command."""

        if obstacles["front"]:
            if not obstacles["right"]:
                return TURN_SPEED, -TURN_SPEED
            if not obstacles["left"]:
                return -TURN_SPEED, TURN_SPEED
            return REVERSE_SPEED, REVERSE_SPEED

        return FORWARD_SPEED, FORWARD_SPEED

    # Logging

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
        print(
            f"Pose: x={self.webots_position[0]:.3f}, "
            f"{WEBOTS_DEPTH_AXIS_NAME}="
            f"{self.webots_position[WEBOTS_DEPTH_AXIS_INDEX]:.3f} | "
            f"cell={self.grid_position}, heading={self.heading}",
            flush=True,
        )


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
        "Mapping: front-only, "
        f"confirm_steps={OBSTACLE_CONFIRMATION_STEPS}",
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

    while robot.step(robot.timestep) != -1:
        step_count += 1

        sensor_values = robot.read_distance_sensors()
        encoder_values = robot.read_encoders()
        robot.update_pose()

        new_blocked_cell = robot.update_map(sensor_values)
        active_path = getattr(algorithm, "path", [])
        robot_left_path = bool(active_path) and robot.grid_position not in active_path
        robot_moved_after_failed_plan = not active_path and robot.grid_position != last_plan_cell
        should_replan = (
            bool(new_blocked_cell) or
            robot_left_path or
            robot_moved_after_failed_plan
        )

        if should_replan and robot.grid_position != FINISH_CELL:
            current_path = algorithm.plan(
                grid=robot.known_map,
                start=robot.grid_position,
                finish=FINISH_CELL,
            )
            last_plan_cell = robot.grid_position

            if new_blocked_cell:
                print(
                    f"\nStep {step_count}: blocked cell discovered at "
                    f"{new_blocked_cell}; replanned path: {current_path}",
                    flush=True,
                )
                robot.print_map()

        algorithm_left_speed, algorithm_right_speed = algorithm.update(
            robot=robot,
            sensor_values=sensor_values,
            encoder_values=encoder_values,
        )

        if robot.grid_position == FINISH_CELL:
            left_speed, right_speed = 0.0, 0.0
        elif algorithm_left_speed == 0.0 and algorithm_right_speed == 0.0:
            obstacles = robot.get_obstacle_summary(sensor_values)
            left_speed, right_speed = robot.get_reactive_wheel_speeds(obstacles)
        else:
            left_speed, right_speed = algorithm_left_speed, algorithm_right_speed

        robot.set_wheel_speeds(left_speed, right_speed)


if __name__ == "__main__":
    main()
