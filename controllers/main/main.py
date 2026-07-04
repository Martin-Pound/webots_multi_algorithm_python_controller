"""
main.py

Lead controller for the EoMA robotics project.

Responsibilities:
- Initialise the e-puck
- Configure sensors and motors
- Maintain robot state
- Provide a simple update loop
- Delegate navigation decisions to a selected algorithm
"""

from algorithms.astar import AStarAlgorithm
from algorithms.wavefront import WavefrontAlgorithm
from controller import Supervisor  # pyright: ignore[reportMissingImports]


ALGORITHM_NAME = "astar"

ALGORITHMS = {
    "astar": AStarAlgorithm,
    "wavefront": WavefrontAlgorithm,
}

# ----------------------------------------------------
# Mapping configuration
# ----------------------------------------------------

GRID_ROWS = 8
GRID_COLS = 8
ARENA_SIZE_METRES = 1.0
CELL_SIZE_METRES = ARENA_SIZE_METRES / GRID_ROWS
ARENA_MIN = -ARENA_SIZE_METRES / 2.0
ARENA_MAX = ARENA_SIZE_METRES / 2.0

# This world is laid out on Webots x/y, with z as height. If your arena is
# truly on x/z, change this to 2 and WEBOTS_DEPTH_AXIS_NAME to "z".
WEBOTS_DEPTH_AXIS_INDEX = 1
WEBOTS_DEPTH_AXIS_NAME = "y"

START_CELL = (7, 0)
FINISH_CELL = (0, 0)
UNKNOWN = "?"
FREE = "0"
OBSTACLE = "1"

# Approximate e-puck distance sensor groupings.
# The world has physical boundary walls. Obstacles are wall/block objects placed
# inside the arena, so the sensors are used to detect local blocked neighbours.
# ps0/ps7 face forwards, ps1/ps2 face right,
# ps5/ps6 face left, and ps3/ps4 face backwards.

FRONT_SENSOR_IDS = (0, 7)
RIGHT_SENSOR_IDS = (1, 2)
LEFT_SENSOR_IDS = (5, 6)
BACK_SENSOR_IDS = (3, 4)


OBSTACLE_THRESHOLD = 180.0
MAPPING_BOTH_FRONT_THRESHOLD = 180.0
MAPPING_STRONG_FRONT_THRESHOLD = 300.0
MAPPING_SUPPORT_FRONT_THRESHOLD = 75.0

# Conservative mapping settings.
# Only permanently map the front neighbour. Side sensors are useful for driving,
# but they are too noisy to permanently mark left/right cells as blocked.
# A front block must be detected for several straight-driving cycles before it
# is confirmed. The mapping check allows asymmetric front hits, but ignores
# single-sensor glances with no support from the other front sensor.
OBSTACLE_MAPPING_DIRECTIONS = ("front",)
OBSTACLE_CONFIRMATION_STEPS = 5

# Basic movement configuration used as a safety fallback while algorithms mature.
FORWARD_SPEED = 3.0
TURN_SPEED = 2.0
REVERSE_SPEED = -2.0
LOG_EVERY_STEPS = 20
LOG_PERIODIC_STATUS = False
LOG_REPLAN_EVENTS = True
SAFETY_OVERRIDE_ENABLED = False
VIRTUAL_GRID_BOUNDARY_ENABLED = True

MIN_STRAIGHT_SPEED_DIFFERENCE = 0.6
HEADING_UPDATE_MARGIN = 0.15

# Movement offsets in grid coordinates.
# Row increases down the grid, column increases to the right.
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


def create_unknown_grid(rows, cols):
    """Create a grid where every cell starts as unknown."""

    return [[UNKNOWN for _ in range(cols)] for _ in range(rows)]


def cell_in_direction(cell, heading):
    """Return the neighbouring cell in the given heading."""

    row, col = cell
    row_offset, col_offset = DIRECTION_OFFSETS[heading]
    return row + row_offset, col + col_offset


def is_inside_grid(cell):
    """Return True if the cell is inside the configured map."""

    row, col = cell
    return 0 <= row < GRID_ROWS and 0 <= col < GRID_COLS


def is_outside_grid(cell):
    """Return True if the cell is outside the configured map."""

    return not is_inside_grid(cell)


def clamp(value, minimum, maximum):
    """Clamp a numeric value to an inclusive range."""

    return max(minimum, min(value, maximum))


def world_position_to_grid(position):
    """Convert Webots world position to an 8x8 grid row/column."""

    world_x = position[0]
    world_depth = position[WEBOTS_DEPTH_AXIS_INDEX]

    col = int((world_x - ARENA_MIN) / CELL_SIZE_METRES)
    row = int((ARENA_MAX - world_depth) / CELL_SIZE_METRES)

    return (
        clamp(row, 0, GRID_ROWS - 1),
        clamp(col, 0, GRID_COLS - 1),
    )


def orientation_to_heading(orientation, previous_heading="N"):
    """Convert the robot orientation matrix to a stable cardinal grid heading.

    The raw orientation can briefly sit between two cardinal directions while
    the e-puck is turning. The margin prevents the heading from flickering
    between directions and corrupting the grid mapping.
    """

    forward_x = orientation[0]
    forward_depth = orientation[WEBOTS_DEPTH_AXIS_INDEX * 3]

    x_strength = abs(forward_x)
    depth_strength = abs(forward_depth)

    if abs(x_strength - depth_strength) < HEADING_UPDATE_MARGIN:
        return previous_heading

    if x_strength > depth_strength:
        return "E" if forward_x >= 0.0 else "W"

    return "N" if forward_depth >= 0.0 else "S"


def turn_heading_left(heading):
    """Return heading after a left turn."""

    headings = ["N", "W", "S", "E"]
    return headings[(headings.index(heading) + 1) % len(headings)]


def turn_heading_right(heading):
    """Return heading after a right turn."""

    headings = ["N", "E", "S", "W"]
    return headings[(headings.index(heading) + 1) % len(headings)]


def turn_heading_back(heading):
    """Return heading after a 180-degree turn."""

    return turn_heading_right(turn_heading_right(heading))


class PathFindingRobot(Supervisor):
    """Wrapper around the Webots e-puck."""

    def __init__(self):
        super().__init__()

        self.robot_node = self.getSelf()
        if self.robot_node is None:
            raise RuntimeError(
                "Supervisor access is required. Set the e-puck supervisor field "
                "to TRUE in the Webots world."
            )

        # Simulation timestep
        self.timestep = int(self.getBasicTimeStep())

        # Motors
        self.left_motor = self.getDevice("left wheel motor")
        self.right_motor = self.getDevice("right wheel motor")

        self.left_motor.setPosition(float("inf"))
        self.right_motor.setPosition(float("inf"))

        self.left_motor.setVelocity(0.0)
        self.right_motor.setVelocity(0.0)

        # Distance sensors
        self.distance_sensors = []

        for i in range(8):
            sensor = self.getDevice(f"ps{i}")
            sensor.enable(self.timestep)
            self.distance_sensors.append(sensor)

        # Wheel encoders
        self.left_encoder = self.getDevice("left wheel sensor")
        self.right_encoder = self.getDevice("right wheel sensor")

        self.left_encoder.enable(self.timestep)
        self.right_encoder.enable(self.timestep)

        # Robot state
        self.finish_cell = FINISH_CELL
        self.webots_position = self.robot_node.getPosition()
        self.grid_position = START_CELL
        self.heading = "N"
        self.update_pose_from_webots()
        self.known_map = create_unknown_grid(GRID_ROWS, GRID_COLS)
        self.pending_obstacle_counts = {}
        self.visited_cells = set()
        self.last_left_speed = 0.0
        self.last_right_speed = 0.0
        self.mark_cell(self.grid_position, FREE)
        self.visited_cells.add(self.grid_position)
        self.mark_cell(FINISH_CELL, "F")
    def is_driving_straight(self):
        """Return True when the robot is moving mostly straight.

        Mapping while turning is unreliable because the heading can be between
        two grid directions and the front sensors may see side walls or corners.
        """

        return abs(self.last_left_speed - self.last_right_speed) <= MIN_STRAIGHT_SPEED_DIFFERENCE

    def get_neighbour_cells(self):
        """Return neighbouring cells relative to the robot's current heading."""

        return {
            "front": cell_in_direction(self.grid_position, self.heading),
            "right": cell_in_direction(self.grid_position, turn_heading_right(self.heading)),
            "left": cell_in_direction(self.grid_position, turn_heading_left(self.heading)),
            "back": cell_in_direction(self.grid_position, turn_heading_back(self.heading)),
        }

    # ----------------------------------------------------
    # Pose functions
    # ----------------------------------------------------

    def update_pose_from_webots(self):
        """Update grid position and heading from the robot's Webots pose."""

        self.webots_position = self.robot_node.getPosition()
        self.grid_position = world_position_to_grid(self.webots_position)
        self.heading = orientation_to_heading(
            self.robot_node.getOrientation(),
            previous_heading=self.heading,
        )

    # ----------------------------------------------------
    # Sensor functions
    # ----------------------------------------------------

    def read_distance_sensors(self):
        """Return all proximity sensor values."""

        return [sensor.getValue() for sensor in self.distance_sensors]

    def read_encoders(self):
        """Return wheel encoder values."""

        return (
            self.left_encoder.getValue(),
            self.right_encoder.getValue()
        )

    def is_sensor_group_blocked(self, sensor_values, sensor_ids):
        """Return True if any sensor in the group detects an obstacle."""

        return any(sensor_values[sensor_id] > OBSTACLE_THRESHOLD for sensor_id in sensor_ids)

    def is_front_mapping_blocked(self, sensor_values):
        """Return True when front sensors provide enough evidence to map a block."""

        front_values = [sensor_values[sensor_id] for sensor_id in FRONT_SENSOR_IDS]
        strongest_front = max(front_values)
        weakest_front = min(front_values)

        both_front_sensors_confirm = weakest_front > MAPPING_BOTH_FRONT_THRESHOLD
        strong_front_with_support = (
            strongest_front > MAPPING_STRONG_FRONT_THRESHOLD and
            weakest_front > MAPPING_SUPPORT_FRONT_THRESHOLD
        )

        return both_front_sensors_confirm or strong_front_with_support

    def get_sensor_summary(self, sensor_values):
        """Convert raw e-puck sensor readings into directional obstacle flags."""

        return {
            "front": self.is_sensor_group_blocked(sensor_values, FRONT_SENSOR_IDS),
            "right": self.is_sensor_group_blocked(sensor_values, RIGHT_SENSOR_IDS),
            "left": self.is_sensor_group_blocked(sensor_values, LEFT_SENSOR_IDS),
            "back": self.is_sensor_group_blocked(sensor_values, BACK_SENSOR_IDS),
        }

    def get_mapping_sensor_summary(self, sensor_values):
        """Return conservative obstacle flags used for permanent map writes."""

        return {
            "front": self.is_front_mapping_blocked(sensor_values),
            "right": False,
            "left": False,
            "back": False,
        }

    def get_virtual_boundary_summary(self):
        """Treat the edge of the 8x8 board as a virtual boundary.

        The updated environment does not use physical wall boundaries, so the
        robot still needs a logical way to avoid leaving the 8x8 grid.
        """

        front_cell = cell_in_direction(self.grid_position, self.heading)
        right_cell = cell_in_direction(self.grid_position, turn_heading_right(self.heading))
        left_cell = cell_in_direction(self.grid_position, turn_heading_left(self.heading))
        back_cell = cell_in_direction(self.grid_position, turn_heading_back(self.heading))

        return {
            "front": is_outside_grid(front_cell),
            "right": is_outside_grid(right_cell),
            "left": is_outside_grid(left_cell),
            "back": is_outside_grid(back_cell),
        }

    def get_navigation_inputs(self, sensor_values, encoder_values):
        """Return the processed inputs used by mapping and navigation."""

        sensor_obstacles = self.get_sensor_summary(sensor_values)
        mapping_obstacles = self.get_mapping_sensor_summary(sensor_values)
        virtual_boundaries = self.get_virtual_boundary_summary()

        if VIRTUAL_GRID_BOUNDARY_ENABLED:
            obstacles = {
                direction: sensor_obstacles[direction] or virtual_boundaries[direction]
                for direction in sensor_obstacles
            }
        else:
            obstacles = sensor_obstacles

        return {
            "raw_sensors": sensor_values,
            "encoders": encoder_values,
            "sensor_obstacles": sensor_obstacles,
            "mapping_obstacles": mapping_obstacles,
            "virtual_boundaries": virtual_boundaries,
            "obstacles": obstacles,
            "grid_position": self.grid_position,
            "heading": self.heading,
        }

    # ----------------------------------------------------
    # Mapping functions
    # ----------------------------------------------------

    def mark_cell(self, cell, value, overwrite_blocked=False):
        """Mark a grid cell if it is inside the map and return True if changed."""

        if is_inside_grid(cell):
            row, col = cell
            current_value = self.known_map[row][col]

            if current_value == OBSTACLE and value == FREE and not overwrite_blocked:
                return False

            if current_value == value:
                return False

            self.known_map[row][col] = value
            return True

        return False

    def mark_obstacle_cell(self, cell):
        """Mark a blocked neighbour without overwriting robot or finish cells."""

        if cell == self.grid_position or cell == FINISH_CELL:
            return False

        return self.mark_cell(cell, OBSTACLE)

    def update_known_map(self, sensor_summary):
        """Update the known map conservatively from the current robot pose.

        The robot's current cell is the most reliable mapping signal, so it is
        marked as free whenever the robot enters it. Proximity sensors are used
        only to confirm blocked neighbouring cells. This avoids permanently
        marking side/back cells as blocked from one noisy sensor reading.
        """

        discovered_blocks = []

        self.mark_cell(self.grid_position, FREE, overwrite_blocked=True)
        self.visited_cells.add(self.grid_position)
        self.mark_cell(FINISH_CELL, "F")

        if not self.is_driving_straight():
            self.pending_obstacle_counts.clear()
            return discovered_blocks

        neighbour_cells = self.get_neighbour_cells()

        for direction, cell in neighbour_cells.items():
            if direction not in OBSTACLE_MAPPING_DIRECTIONS:
                continue

            if not is_inside_grid(cell):
                continue

            if cell == self.grid_position or cell == FINISH_CELL:
                self.pending_obstacle_counts.pop(cell, None)
                continue

            if sensor_summary[direction]:
                self.pending_obstacle_counts[cell] = self.pending_obstacle_counts.get(cell, 0) + 1

                if self.pending_obstacle_counts[cell] >= OBSTACLE_CONFIRMATION_STEPS:
                    if self.mark_obstacle_cell(cell):
                        discovered_blocks.append(
                            {
                                "direction": direction,
                                "cell": cell,
                                "confirmation_count": self.pending_obstacle_counts[cell],
                            }
                        )
            else:
                self.pending_obstacle_counts.pop(cell, None)

        return discovered_blocks

    def print_known_map(self):
        """Print the current known map in the Webots terminal."""

        print("\n" + "-" * ((GRID_COLS * 2) + 3))

        for row_index, row in enumerate(self.known_map):
            rendered_row = "| "

            for col_index, value in enumerate(row):
                if (row_index, col_index) == self.grid_position:
                    rendered_row += HEADING_SYMBOLS[self.heading] + " "
                else:
                    rendered_row += value + " "

            rendered_row += "|"
            print(rendered_row)

        print("-" * ((GRID_COLS * 2) + 3))
        depth_value = self.webots_position[WEBOTS_DEPTH_AXIS_INDEX]
        print(
            f"Robot Pose | x={self.webots_position[0]:.3f}, "
            f"{WEBOTS_DEPTH_AXIS_NAME}={depth_value:.3f}, "
            f"z(height)={self.webots_position[2]:.3f} | "
            f"Grid Cell = {self.grid_position}, "
            f"Heading = {self.heading}"
        )

    def print_navigation_inputs(self, navigation_inputs, step_count):
        """Print processed sensor and navigation inputs for debugging."""

        obstacles = navigation_inputs["obstacles"]
        sensor_obstacles = navigation_inputs["sensor_obstacles"]
        mapping_obstacles = navigation_inputs["mapping_obstacles"]
        virtual_boundaries = navigation_inputs["virtual_boundaries"]
        raw_sensors = navigation_inputs["raw_sensors"]
        left_encoder, right_encoder = navigation_inputs["encoders"]

        print("\n" + "=" * 55, flush=True)
        print(f"Step: {step_count}", flush=True)
        print(
            "Raw sensors: "
            + ", ".join(f"ps{i}={value:.1f}" for i, value in enumerate(raw_sensors)),
            flush=True,
        )
        print(
            "Obstacle summary: "
            f"front={obstacles['front']} | "
            f"right={obstacles['right']} | "
            f"left={obstacles['left']} | "
            f"back={obstacles['back']}",
            flush=True,
        )
        print(
            "Block sensor obstacles: "
            f"front={sensor_obstacles['front']} | "
            f"right={sensor_obstacles['right']} | "
            f"left={sensor_obstacles['left']} | "
            f"back={sensor_obstacles['back']}",
            flush=True,
        )
        print(
            "Mapping confirmations: "
            f"front={mapping_obstacles['front']} | "
            f"right={mapping_obstacles['right']} | "
            f"left={mapping_obstacles['left']} | "
            f"back={mapping_obstacles['back']}",
            flush=True,
        )
        print(
            "Virtual grid boundaries: "
            f"front={virtual_boundaries['front']} | "
            f"right={virtual_boundaries['right']} | "
            f"left={virtual_boundaries['left']} | "
            f"back={virtual_boundaries['back']}",
            flush=True,
        )
        print(
            f"Encoders: left={left_encoder:.3f}, right={right_encoder:.3f}",
            flush=True,
        )
        print(
            f"Webots pose: x={self.webots_position[0]:.3f}, "
            f"{WEBOTS_DEPTH_AXIS_NAME}={self.webots_position[WEBOTS_DEPTH_AXIS_INDEX]:.3f}, "
            f"z(height)={self.webots_position[2]:.3f}",
            flush=True,
        )
        print(
            f"Grid state: cell={self.grid_position}, heading={self.heading}",
            flush=True,
        )
        print(
            f"Visited cells: {len(self.visited_cells)} | "
            f"Pending obstacle confirmations: {self.pending_obstacle_counts}",
            flush=True,
        )
        print(
            f"Last wheel speeds: left={self.last_left_speed:.2f}, "
            f"right={self.last_right_speed:.2f}, "
            f"driving_straight={self.is_driving_straight()}",
            flush=True,
        )

    # ----------------------------------------------------
    # Motor functions
    # ----------------------------------------------------

    def set_wheel_speeds(self, left_speed, right_speed):
        """Set wheel speeds."""

        self.last_left_speed = left_speed
        self.last_right_speed = right_speed
        self.left_motor.setVelocity(left_speed)
        self.right_motor.setVelocity(right_speed)

    def stop(self):
        self.set_wheel_speeds(0.0, 0.0)

    def get_reactive_wheel_speeds(self, sensor_summary):
        """Return simple obstacle-avoidance wheel speeds.

        This is a safety fallback so the robot starts traversing the rock grid while
        the A* and wavefront algorithms are still being developed.
        """

        if sensor_summary["front"]:
            if not sensor_summary["right"]:
                # Turn right on the spot.
                return TURN_SPEED, -TURN_SPEED
            if not sensor_summary["left"]:
                # Turn left on the spot.
                return -TURN_SPEED, TURN_SPEED

            # If blocked in front and both sides are blocked, reverse slowly.
            return REVERSE_SPEED, REVERSE_SPEED

        # Clear ahead, so continue forwards.
        return FORWARD_SPEED, FORWARD_SPEED

    # ----------------------------------------------------
    # Update
    # ----------------------------------------------------

    def update(self):
        """Read sensors and update robot state."""

        sensor_values = self.read_distance_sensors()
        encoder_values = self.read_encoders()
        self.update_pose_from_webots()
        navigation_inputs = self.get_navigation_inputs(sensor_values, encoder_values)

        discovered_blocks = self.update_known_map(navigation_inputs["mapping_obstacles"])

        return sensor_values, encoder_values, navigation_inputs, discovered_blocks


def main():

    robot = PathFindingRobot()
    algorithm_class = ALGORITHMS.get(ALGORITHM_NAME)

    if algorithm_class is None:
        available_algorithms = ", ".join(sorted(ALGORITHMS))
        raise ValueError(
            f"Unknown algorithm '{ALGORITHM_NAME}'. "
            f"Choose one of: {available_algorithms}"
        )

    algorithm = algorithm_class()

    print("Robot Initialised")
    print(f"Navigation algorithm: {algorithm.name}")
    print(f"Safety override enabled: {SAFETY_OVERRIDE_ENABLED}", flush=True)
    print(f"Virtual grid boundary enabled: {VIRTUAL_GRID_BOUNDARY_ENABLED}", flush=True)
    print(
        "Mapping front thresholds: "
        f"both>{MAPPING_BOTH_FRONT_THRESHOLD:.0f}, "
        f"strong>{MAPPING_STRONG_FRONT_THRESHOLD:.0f}, "
        f"support>{MAPPING_SUPPORT_FRONT_THRESHOLD:.0f}, "
        f"confirm_steps={OBSTACLE_CONFIRMATION_STEPS}",
        flush=True,
    )
    step_count = 0
    latest_planned_path = []
    replan_counts = {
        "initial": 0,
        "new_block": 0,
        "off_path": 0,
        "empty_path_retry": 0,
    }
    total_replans = 0

    while robot.step(robot.timestep) != -1:

        step_count += 1

        sensor_values, encoder_values, navigation_inputs, discovered_blocks = robot.update()

        active_path = getattr(algorithm, "path", [])
        path_is_empty = len(active_path) == 0
        off_planned_path = bool(active_path) and robot.grid_position not in active_path
        replan_reasons = []

        if step_count == 1:
            replan_reasons.append("initial")

        if discovered_blocks:
            replan_reasons.append("new_block")

        if robot.grid_position != FINISH_CELL and off_planned_path:
            replan_reasons.append("off_path")

        if robot.grid_position != FINISH_CELL and path_is_empty and step_count != 1:
            replan_reasons.append("empty_path_retry")

        needs_replan = (
            len(replan_reasons) > 0
        )

        if needs_replan:
            previous_path = latest_planned_path
            latest_planned_path = algorithm.plan(
                grid=robot.known_map,
                start=robot.grid_position,
                finish=FINISH_CELL,
            )

            total_replans += 1

            for reason in replan_reasons:
                replan_counts[reason] += 1

            path_changed = latest_planned_path != previous_path

            if LOG_REPLAN_EVENTS:
                robot.print_navigation_inputs(navigation_inputs, step_count)
                print(
                    f"Replan #{total_replans} with {algorithm.name}",
                    flush=True,
                )
                print(
                    f"Reasons: {', '.join(replan_reasons)} | "
                    f"counts={replan_counts}",
                    flush=True,
                )

                if discovered_blocks:
                    print(
                        f"New blocked cells: {discovered_blocks}",
                        flush=True,
                    )

                print(
                    f"Planned path from {robot.grid_position} to {FINISH_CELL}: "
                    f"{latest_planned_path}",
                    flush=True,
                )
                print(
                    f"Path length: {len(latest_planned_path)} | "
                    f"path_changed={path_changed}",
                    flush=True,
                )

                if not latest_planned_path and robot.grid_position != FINISH_CELL:
                    print(
                        "No path found from current map. Future replans are likely "
                        "empty_path_retry until the robot enters a new cell or "
                        "discovers another blocked cell.",
                        flush=True,
                    )

                robot.print_known_map()

        algorithm_left_speed, algorithm_right_speed = algorithm.update(
            robot=robot,
            sensor_values=sensor_values,
            encoder_values=encoder_values,
        )

        reactive_left_speed, reactive_right_speed = robot.get_reactive_wheel_speeds(
            navigation_inputs["obstacles"]
        )

        if robot.grid_position == FINISH_CELL:
            left_speed = 0.0
            right_speed = 0.0
            decision_source = "finish reached"
        elif SAFETY_OVERRIDE_ENABLED and navigation_inputs["obstacles"]["front"]:
            left_speed = reactive_left_speed
            right_speed = reactive_right_speed
            decision_source = "reactive safety override"
        elif algorithm_left_speed == 0.0 and algorithm_right_speed == 0.0:
            left_speed = reactive_left_speed
            right_speed = reactive_right_speed
            decision_source = "reactive fallback"
        else:
            left_speed = algorithm_left_speed
            right_speed = algorithm_right_speed
            decision_source = algorithm.name

        robot.set_wheel_speeds(left_speed, right_speed)

        if LOG_PERIODIC_STATUS and step_count % LOG_EVERY_STEPS == 0:
            robot.print_navigation_inputs(navigation_inputs, step_count)
            print(
                f"Wheel command: left={left_speed:.2f}, right={right_speed:.2f} "
                f"({decision_source})",
                flush=True,
            )
            print(
                f"Current planned path: {latest_planned_path}",
                flush=True,
            )
            print(
                f"Replan counts: total={total_replans}, by_reason={replan_counts}",
                flush=True,
            )
            robot.print_known_map()


if __name__ == "__main__":
    main()
