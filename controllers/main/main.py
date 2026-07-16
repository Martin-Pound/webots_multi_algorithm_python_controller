"""
main.py

Simple Webots e-puck path-finding controller.

Control sequence:

1. Convert the robot's Webots position into an 8x8 grid cell.
2. Plan a path using A*, Wavefront, BFS or DFS.
3. Turn towards the next path cell.
4. Drive towards the centre of that cell.
5. If the front sensors detect an obstacle while driving forwards:
   - Stop the robot.
   - Mark the next path cell as blocked.
   - Replan the route.
6. Print the map, world position, grid position and elapsed time.
"""

import math

from algorithms.astar import AStarAlgorithm
from algorithms.wavefront import WavefrontAlgorithm
from algorithms.breadth_first_search import BreadthFirstSearchAlgorithm
from algorithms.depth_first_search import DepthFirstSearchAlgorithm
from controller import Supervisor  # pyright: ignore[reportMissingImports]


# ----------------------------------------------------
# Algorithm selection
# ----------------------------------------------------

ALGORITHM_NAME = "wavefront"

ALGORITHMS = {
    "astar": AStarAlgorithm,
    "wavefront": WavefrontAlgorithm,
    "bfs": BreadthFirstSearchAlgorithm,
    "dfs": DepthFirstSearchAlgorithm,
}


# ----------------------------------------------------
# Grid and world configuration
# ----------------------------------------------------

GRID_ROWS = 8
GRID_COLS = 8

ARENA_SIZE_METRES = 1.0
CELL_SIZE_METRES = ARENA_SIZE_METRES / GRID_ROWS

ARENA_MIN = -ARENA_SIZE_METRES / 2.0
ARENA_MAX = ARENA_SIZE_METRES / 2.0

# The Webots world uses x/y as the floor plane.
DEPTH_AXIS_INDEX = 1
DEPTH_AXIS_NAME = "y"

FINISH_CELL = (0, 0)
RETURN_CELL = (7,0)

UNKNOWN = "?"
FREE = "0"
BLOCKED = "1"
FINISH = "F"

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
# Sensor and movement configuration
# ----------------------------------------------------

FRONT_SENSOR_IDS = (0,7)
LEFT_SIDE_SENSOR_ID = 5
RIGHT_SIDE_SENSOR_ID = 2

# Tune this threshold using the raw sensor output.
FRONT_OBSTACLE_THRESHOLD = 100.0

# Activate side correction only when the robot is almost touching a wall.
SIDE_WALL_THRESHOLD = 1000.0
SIDE_WHEEL_BOOST = 0.15

FORWARD_SPEED = 3
MIN_FORWARD_SPEED = 0.8
TURN_SPEED = 1.8

# The e-puck TOF output is approximately equivalent to millimetres.
TOF_SLOWING_DISTANCE = 2 * CELL_SIZE_METRES * 1000.0
TOF_CLOSE_DISTANCE = 25.0

# Consider the robot aligned when its angular error is below this value.
HEADING_TOLERANCE_RADIANS = 0.10


# Consider a cell centre reached when the robot is within this distance.
CELL_CENTRE_TOLERANCE_METRES = 0.015

# Correct the steering while driving towards the exact centre of a cell.
STEERING_GAIN = 1.5
MAX_STEERING_CORRECTION = 0.8

LOG_EVERY_STEPS = 50


# ----------------------------------------------------
# Grid helper functions
# ----------------------------------------------------

def create_grid():
    """Create an unknown 8x8 occupancy grid."""

    return [
        [UNKNOWN for _ in range(GRID_COLS)]
        for _ in range(GRID_ROWS)
    ]


def clamp(value, minimum, maximum):
    """Keep a value inside a defined range."""

    return max(minimum, min(value, maximum))


def is_inside_grid(cell):
    """Return True if a cell is inside the 8x8 grid."""

    row, col = cell

    return (
        0 <= row < GRID_ROWS
        and 0 <= col < GRID_COLS
    )


def world_position_to_grid(position):
    """Convert a Webots world position into a grid cell."""

    world_x = position[0]
    world_depth = position[DEPTH_AXIS_INDEX]

    col = int((world_x - ARENA_MIN) / CELL_SIZE_METRES)
    row = int((ARENA_MAX - world_depth) / CELL_SIZE_METRES)

    return (
        clamp(row, 0, GRID_ROWS - 1),
        clamp(col, 0, GRID_COLS - 1),
    )


def grid_cell_to_world_position(cell):
    """Return the Webots coordinates at the centre of a grid cell."""

    row, col = cell

    world_x = ARENA_MIN + (col + 0.5) * CELL_SIZE_METRES
    world_depth = ARENA_MAX - (row + 0.5) * CELL_SIZE_METRES

    return world_x, world_depth


def heading_for_cells(current_cell, next_cell):
    """Return the cardinal heading needed to enter the next cell."""

    current_row, current_col = current_cell
    next_row, next_col = next_cell

    row_difference = next_row - current_row
    col_difference = next_col - current_col

    if row_difference < 0:
        return "N"

    if row_difference > 0:
        return "S"

    if col_difference > 0:
        return "E"

    if col_difference < 0:
        return "W"

    return None


def heading_to_angle(heading):
    """Convert a grid heading into a world-plane angle."""

    angles = {
        "E": 0.0,
        "N": math.pi / 2.0,
        "W": math.pi,
        "S": -math.pi / 2.0,
    }

    return angles[heading]


def normalise_angle(angle):
    """Normalise an angle into the range -pi to pi."""

    while angle > math.pi:
        angle -= 2.0 * math.pi

    while angle < -math.pi:
        angle += 2.0 * math.pi

    return angle


def orientation_to_angle(orientation):
    """Return the robot's forward angle on the x/y ground plane."""

    forward_x = orientation[0]
    forward_depth = orientation[3]

    return math.atan2(forward_depth, forward_x)


def angle_to_heading(angle):
    """Convert a world angle into the closest cardinal heading."""

    heading_angles = {
        "E": 0.0,
        "N": math.pi / 2.0,
        "W": math.pi,
        "S": -math.pi / 2.0,
    }

    return min(
        heading_angles,
        key=lambda heading: abs(
            normalise_angle(angle - heading_angles[heading])
        ),
    )


# ----------------------------------------------------
# Robot controller
# ----------------------------------------------------

class PathFindingRobot(Supervisor):
    """Webots e-puck wrapper for pose, sensing, mapping and movement."""

    def __init__(self):
        super().__init__()

        self.robot_node = self.getSelf()

        if self.robot_node is None:
            raise RuntimeError(
                "Set the e-puck supervisor field to TRUE."
            )

        self.timestep = int(self.getBasicTimeStep())

        # Motors
        self.left_motor = self.getDevice("left wheel motor")
        self.right_motor = self.getDevice("right wheel motor")

        self.left_motor.setPosition(float("inf"))
        self.right_motor.setPosition(float("inf"))

        # Proximity and TOF sensors.
        self.front_sensors = []

        for sensor_id in FRONT_SENSOR_IDS:
            sensor = self.getDevice(f"ps{sensor_id}")
            sensor.enable(self.timestep)
            self.front_sensors.append(sensor)

        self.left_side_sensor = self.getDevice(
            f"ps{LEFT_SIDE_SENSOR_ID}"
        )
        self.right_side_sensor = self.getDevice(
            f"ps{RIGHT_SIDE_SENSOR_ID}"
        )
        self.left_side_sensor.enable(self.timestep)
        self.right_side_sensor.enable(self.timestep)

        self.tof_sensor = self.getDevice("tof")
        self.tof_sensor.enable(self.timestep)

        # Robot state.
        self.world_position = self.robot_node.getPosition()
        self.grid_position = world_position_to_grid(
            self.world_position
        )

        self.angle = orientation_to_angle(
            self.robot_node.getOrientation()
        )

        self.heading = angle_to_heading(self.angle)

        # Occupancy map.
        self.grid = create_grid()
        self.mark_current_cell_free()
        self.mark_cell(FINISH_CELL, FINISH)

        self.set_wheel_speeds(0.0, 0.0)

    # ------------------------------------------------
    # Pose
    # ------------------------------------------------

    def update_pose(self):
        """Update world position, grid position, angle and heading."""

        self.world_position = self.robot_node.getPosition()

        self.grid_position = world_position_to_grid(
            self.world_position
        )

        self.angle = orientation_to_angle(
            self.robot_node.getOrientation()
        )

        self.heading = angle_to_heading(self.angle)

    # ------------------------------------------------
    # Sensors
    # ------------------------------------------------

    def read_front_sensors(self):
        """Return both front proximity sensor values."""

        return [
            sensor.getValue()
            for sensor in self.front_sensors
        ]

    def front_obstacle_detected(self):
        """Return True if either front sensor detects an obstacle."""

        values = self.read_front_sensors()

        return max(values) > FRONT_OBSTACLE_THRESHOLD

    def apply_side_wall_correction(self, left_speed, right_speed):
        """Apply a very small correction when almost touching a side wall."""

        left_close = (
            self.left_side_sensor.getValue() > SIDE_WALL_THRESHOLD
        )
        right_close = (
            self.right_side_sensor.getValue() > SIDE_WALL_THRESHOLD
        )

        if left_close:
            left_speed += SIDE_WHEEL_BOOST
            print("Side correction: steering right", flush=True)

        if right_close:
            right_speed += SIDE_WHEEL_BOOST
            print("Side correction: steering left", flush=True)

        return left_speed, right_speed

    def tof_forward_speed(self):
        """Reduce forward speed smoothly inside two cell lengths."""

        distance = self.tof_sensor.getValue()

        if distance >= TOF_SLOWING_DISTANCE:
            return FORWARD_SPEED

        progress = (
            distance - TOF_CLOSE_DISTANCE
        ) / (
            TOF_SLOWING_DISTANCE - TOF_CLOSE_DISTANCE
        )

        progress = clamp(progress, 0.0, 1.0)

        return MIN_FORWARD_SPEED + progress * (
            FORWARD_SPEED - MIN_FORWARD_SPEED
        )

    # ------------------------------------------------
    # Mapping
    # ------------------------------------------------

    def mark_cell(self, cell, value):
        """Save a value into the occupancy grid."""

        if not is_inside_grid(cell):
            return False

        row, col = cell

        if self.grid[row][col] == value:
            return False

        self.grid[row][col] = value

        return True

    def mark_current_cell_free(self):
        """Mark the robot's current cell as travelled and free."""

        self.mark_cell(
            self.grid_position,
            FREE,
        )

        self.mark_cell(
            FINISH_CELL,
            FINISH,
        )

    def mark_next_cell_blocked(self, next_cell):
        """Mark the next planned cell as blocked."""

        if not is_inside_grid(next_cell):
            return False

        if next_cell == FINISH_CELL:
            return False

        if next_cell == self.grid_position:
            return False

        return self.mark_cell(
            next_cell,
            BLOCKED,
        )

    # ------------------------------------------------
    # Movement
    # ------------------------------------------------

    def set_wheel_speeds(self, left_speed, right_speed):
        """Send velocity commands to the wheel motors."""

        self.left_motor.setVelocity(left_speed)
        self.right_motor.setVelocity(right_speed)

    def stop(self):
        """Stop both wheels."""

        self.set_wheel_speeds(0.0, 0.0)

    def distance_to_cell_centre(self, cell):
        """Return distance from the robot to a cell centre."""

        target_x, target_depth = grid_cell_to_world_position(
            cell
        )

        current_x = self.world_position[0]
        current_depth = self.world_position[DEPTH_AXIS_INDEX]

        return math.hypot(
            target_x - current_x,
            target_depth - current_depth,
        )

    def angle_to_cell_centre(self, cell):
        """Return the angle from the robot to the exact centre of a cell."""

        target_x, target_depth = grid_cell_to_world_position(cell)
        current_x = self.world_position[0]
        current_depth = self.world_position[DEPTH_AXIS_INDEX]

        return math.atan2(
            target_depth - current_depth,
            target_x - current_x,
        )

    def turn_towards_heading(self, target_heading):
        """Turn towards the requested cardinal heading.

        Returns True once the robot is aligned.
        """

        target_angle = heading_to_angle(target_heading)

        angle_error = normalise_angle(
            target_angle - self.angle
        )

        if abs(angle_error) <= HEADING_TOLERANCE_RADIANS:
            self.stop()
            return True

        if angle_error > 0:
            self.set_wheel_speeds(
                -TURN_SPEED,
                TURN_SPEED,
            )
        else:
            self.set_wheel_speeds(
                TURN_SPEED,
                -TURN_SPEED,
            )

        return False

    def drive_to_cell(self, target_cell):
        """Drive towards a cell centre while avoiding wall scraping."""

        distance = self.distance_to_cell_centre(target_cell)

        if distance <= CELL_CENTRE_TOLERANCE_METRES:
            self.stop()
            return True

        target_angle = self.angle_to_cell_centre(target_cell)
        angle_error = normalise_angle(target_angle - self.angle)

        forward_speed = self.tof_forward_speed()
        maximum_correction = min(
            MAX_STEERING_CORRECTION,
            forward_speed * 0.5,
        )

        steering_correction = clamp(
            STEERING_GAIN * angle_error,
            -maximum_correction,
            maximum_correction,
        )

        left_speed = forward_speed - steering_correction
        right_speed = forward_speed + steering_correction

        left_speed, right_speed = self.apply_side_wall_correction(
            left_speed,
            right_speed,
        )

        self.set_wheel_speeds(left_speed, right_speed)

        return False

    # ------------------------------------------------
    # Output
    # ------------------------------------------------

    def print_state(self, path, elapsed_time):
        """Print the occupancy map and current robot state."""

        print("\n" + "-" * 19, flush=True)

        for row_index, row in enumerate(self.grid):
            output = "| "

            for col_index, value in enumerate(row):
                cell = row_index, col_index

                if cell == self.grid_position:
                    output += HEADING_SYMBOLS[self.heading] + " "
                else:
                    output += value + " "

            print(output + "|", flush=True)

        print("-" * 19, flush=True)

        print(
            f"World position: "
            f"x={self.world_position[0]:.3f}, "
            f"{DEPTH_AXIS_NAME}="
            f"{self.world_position[DEPTH_AXIS_INDEX]:.3f}",
            flush=True,
        )

        print(
            f"Grid position: {self.grid_position} | "
            f"Heading: {self.heading}",
            flush=True,
        )

        print(
            f"Path: {path}",
            flush=True,
        )

        print(
            f"Elapsed time: {elapsed_time:.2f} seconds",
            flush=True,
        )


# ----------------------------------------------------
# Main controller
# ----------------------------------------------------

def main():
    robot = PathFindingRobot()

    algorithm_class = ALGORITHMS.get(
        ALGORITHM_NAME
    )

    if algorithm_class is None:
        raise ValueError(
            f"Unknown algorithm: {ALGORITHM_NAME}"
        )

    algorithm = algorithm_class()

    print("Robot initialised", flush=True)
    print(f"Algorithm: {algorithm.name}", flush=True)

    start_time = robot.getTime()
    current_goal = FINISH_CELL
    returning_to_return_cell = False

    path = algorithm.plan(
        grid=robot.grid,
        start=robot.grid_position,
        finish=current_goal,
    )

    movement_state = "TURN"
    target_cell = None
    target_heading = None

    step_count = 0
    last_printed_cell = robot.grid_position

    robot.print_state(
        path=path,
        elapsed_time=0.0,
    )

    while robot.step(robot.timestep) != -1:
        step_count += 1

        robot.update_pose()
        robot.mark_current_cell_free()


        # Replan if no usable path is available.
        if len(path) < 2:
            path = algorithm.plan(
                grid=robot.grid,
                start=robot.grid_position,
                finish=current_goal,
            )

            if len(path) < 2:
                robot.stop()

                print(
                    f"No path to {current_goal} could be found.",
                    flush=True,
                )

                break

        # Select the next cell.
        next_cell = path[1]

        if target_cell != next_cell:
            target_cell = next_cell

            target_heading = heading_for_cells(
                robot.grid_position,
                target_cell,
            )

            movement_state = "TURN"

        # ------------------------------------------------
        # Turn phase
        # ------------------------------------------------

        if movement_state == "TURN":
            aligned = robot.turn_towards_heading(
                target_heading
            )

            if aligned:
                movement_state = "DRIVE"

        # ------------------------------------------------
        # Drive phase
        # ------------------------------------------------

        elif movement_state == "DRIVE":
            # Only map obstacles while aligned and driving forward.
            if robot.front_obstacle_detected():
                robot.stop()

                newly_blocked = robot.mark_next_cell_blocked(
                    target_cell
                )

                if newly_blocked:
                    print(
                        f"\nBlocked cell detected: {target_cell}",
                        flush=True,
                    )

                path = algorithm.plan(
                    grid=robot.grid,
                    start=robot.grid_position,
                    finish=current_goal,
                )

                target_cell = None
                target_heading = None
                movement_state = "TURN"

            else:
                reached_centre = robot.drive_to_cell(
                    target_cell
                )

                if reached_centre:
                    robot.update_pose()
                    robot.mark_current_cell_free()

                    completed_cell = target_cell

                    # Only advance the path after the exact target centre has
                    # been reached. Entering the cell boundary is not enough.
                    if len(path) >= 2 and path[1] == completed_cell:
                        path.pop(0)

                    if completed_cell == current_goal:
                        robot.stop()
                        elapsed_time = robot.getTime() - start_time

                        if not returning_to_return_cell:
                            print(
                                f"\nFinish reached in {elapsed_time:.2f} seconds. "
                                f"Returning to {RETURN_CELL}.",
                                flush=True,
                            )

                            current_goal = RETURN_CELL
                            returning_to_return_cell = True
                            path = algorithm.plan(
                                grid=robot.grid,
                                start=robot.grid_position,
                                finish=current_goal,
                            )

                            target_cell = None
                            target_heading = None
                            movement_state = "TURN"

                            robot.print_state(
                                path=path,
                                elapsed_time=elapsed_time,
                            )

                            continue

                        print(
                            f"\nReturn cell reached in {elapsed_time:.2f} seconds.",
                            flush=True,
                        )

                        robot.print_state(
                            path=path,
                            elapsed_time=elapsed_time,
                        )

                        break

                    target_cell = None
                    target_heading = None
                    movement_state = "TURN"

        # ------------------------------------------------
        # Logging
        # ------------------------------------------------

        should_print = (
            robot.grid_position != last_printed_cell
            or step_count % LOG_EVERY_STEPS == 0
        )

        if should_print:
            elapsed_time = robot.getTime() - start_time

            robot.print_state(
                path=path,
                elapsed_time=elapsed_time,
            )

            last_printed_cell = robot.grid_position


if __name__ == "__main__":
    main()
