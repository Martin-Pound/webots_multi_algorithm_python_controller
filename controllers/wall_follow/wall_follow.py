"""Reactive wall-following controller for the Webots e-puck.

This is deliberately independent of ``main.py`` and does not use a path
planner.  At the centre of every grid cell the robot maps the three cells it
can sense, then applies either the right- or left-hand wall-following rule.

Map symbols:
    ? unknown, 0 sensed free, 1 blocked, R travelled, F finish
"""

import math

from controller import Supervisor  # pyright: ignore[reportMissingImports]


# ----------------------------------------------------
# Wall-following and arena configuration
# ----------------------------------------------------

# Change this to "LEFT" to test the left-hand rule.
FOLLOW_SIDE = "RIGHT"

GRID_ROWS = 8
GRID_COLS = 8
ARENA_SIZE_METRES = 1.0
CELL_SIZE_METRES = ARENA_SIZE_METRES / GRID_ROWS
ARENA_MIN = -ARENA_SIZE_METRES / 2.0
ARENA_MAX = ARENA_SIZE_METRES / 2.0

# This project uses x/y as the floor plane.
DEPTH_AXIS_INDEX = 1
DEPTH_AXIS_NAME = "y"

FINISH_CELL = (0, 0)

UNKNOWN = "?"
FREE = "0"
BLOCKED = "1"
TRAVELLED = "R"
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

RIGHT_OF = {"N": "E", "E": "S", "S": "W", "W": "N"}
LEFT_OF = {value: key for key, value in RIGHT_OF.items()}
OPPOSITE_OF = {"N": "S", "E": "W", "S": "N", "W": "E"}


# ----------------------------------------------------
# Sensor and movement configuration
# ----------------------------------------------------

# ps0 and ps7 face forwards; ps2 and ps5 face to either side on the e-puck.
FRONT_SENSOR_IDS = (0, 7)
LEFT_SENSOR_ID = 5
RIGHT_SENSOR_ID = 2

# Proximity values increase as an obstacle gets closer.  This is intentionally
# easy to tune because the exact response is defined by the world's sensor
# lookup table.
WALL_THRESHOLD = 100.0

FORWARD_SPEED = 3.0
TURN_SPEED = 1.8
HEADING_TOLERANCE_RADIANS = 0.10
CELL_CENTRE_TOLERANCE_METRES = 0.015
STEERING_GAIN = 1.5
MAX_STEERING_CORRECTION = 0.8
LOG_EVERY_STEPS = 50


# ----------------------------------------------------
# Grid and angle helpers
# ----------------------------------------------------

def create_grid():
    """Return a new unknown occupancy grid."""

    return [[UNKNOWN for _ in range(GRID_COLS)] for _ in range(GRID_ROWS)]


def clamp(value, minimum, maximum):
    return max(minimum, min(value, maximum))


def is_inside_grid(cell):
    row, col = cell
    return 0 <= row < GRID_ROWS and 0 <= col < GRID_COLS


def adjacent_cell(cell, heading):
    row_offset, col_offset = DIRECTION_OFFSETS[heading]
    return cell[0] + row_offset, cell[1] + col_offset


def world_position_to_grid(position):
    world_x = position[0]
    world_depth = position[DEPTH_AXIS_INDEX]
    col = int((world_x - ARENA_MIN) / CELL_SIZE_METRES)
    row = int((ARENA_MAX - world_depth) / CELL_SIZE_METRES)
    return (
        clamp(row, 0, GRID_ROWS - 1),
        clamp(col, 0, GRID_COLS - 1),
    )


def grid_cell_to_world_position(cell):
    row, col = cell
    world_x = ARENA_MIN + (col + 0.5) * CELL_SIZE_METRES
    world_depth = ARENA_MAX - (row + 0.5) * CELL_SIZE_METRES
    return world_x, world_depth


def heading_to_angle(heading):
    return {
        "E": 0.0,
        "N": math.pi / 2.0,
        "W": math.pi,
        "S": -math.pi / 2.0,
    }[heading]


def normalise_angle(angle):
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def orientation_to_angle(orientation):
    return math.atan2(orientation[3], orientation[0])


def angle_to_heading(angle):
    headings = {
        "E": 0.0,
        "N": math.pi / 2.0,
        "W": math.pi,
        "S": -math.pi / 2.0,
    }
    return min(
        headings,
        key=lambda heading: abs(normalise_angle(angle - headings[heading])),
    )


# ----------------------------------------------------
# Robot controller
# ----------------------------------------------------

class WallFollowingRobot(Supervisor):
    """E-puck pose, sensing, mapping and cell-centred motion."""

    def __init__(self):
        super().__init__()

        self.robot_node = self.getSelf()
        if self.robot_node is None:
            raise RuntimeError("Set the e-puck supervisor field to TRUE.")

        self.timestep = int(self.getBasicTimeStep())

        self.left_motor = self.getDevice("left wheel motor")
        self.right_motor = self.getDevice("right wheel motor")
        self.left_motor.setPosition(float("inf"))
        self.right_motor.setPosition(float("inf"))

        self.front_sensors = []
        for sensor_id in FRONT_SENSOR_IDS:
            sensor = self.getDevice(f"ps{sensor_id}")
            sensor.enable(self.timestep)
            self.front_sensors.append(sensor)

        self.left_sensor = self.getDevice(f"ps{LEFT_SENSOR_ID}")
        self.right_sensor = self.getDevice(f"ps{RIGHT_SENSOR_ID}")
        self.left_sensor.enable(self.timestep)
        self.right_sensor.enable(self.timestep)

        self.world_position = self.robot_node.getPosition()
        self.grid_position = world_position_to_grid(self.world_position)
        self.angle = orientation_to_angle(self.robot_node.getOrientation())
        self.heading = angle_to_heading(self.angle)

        self.grid = create_grid()
        self.travelled_cells = set()
        self.mark_current_cell_travelled()
        self.mark_finish()
        self.stop()

    # ------------------------------------------------
    # Pose and sensing
    # ------------------------------------------------

    def update_pose(self):
        self.world_position = self.robot_node.getPosition()
        self.grid_position = world_position_to_grid(self.world_position)
        self.angle = orientation_to_angle(self.robot_node.getOrientation())
        self.heading = angle_to_heading(self.angle)

    def read_walls(self):
        """Return wall booleans and raw values for left/front/right."""

        values = {
            "left": self.left_sensor.getValue(),
            "front": max(sensor.getValue() for sensor in self.front_sensors),
            "right": self.right_sensor.getValue(),
        }
        walls = {
            direction: value > WALL_THRESHOLD
            for direction, value in values.items()
        }
        return walls, values

    # ------------------------------------------------
    # Mapping
    # ------------------------------------------------

    def mark_finish(self):
        if FINISH_CELL not in self.travelled_cells:
            row, col = FINISH_CELL
            self.grid[row][col] = FINISH

    def mark_current_cell_travelled(self):
        self.travelled_cells.add(self.grid_position)
        row, col = self.grid_position
        self.grid[row][col] = TRAVELLED

    def mark_sensed_cell(self, heading, blocked):
        """Map the adjacent cell; the arena edge is implicitly a wall."""

        cell = adjacent_cell(self.grid_position, heading)
        if not is_inside_grid(cell):
            return

        if cell in self.travelled_cells:
            return

        row, col = cell
        self.grid[row][col] = BLOCKED if blocked else FREE
        self.mark_finish()

    def sense_and_map(self):
        """Read and map left, front and right relative to current heading."""

        walls, values = self.read_walls()
        relative_headings = {
            "left": LEFT_OF[self.heading],
            "front": self.heading,
            "right": RIGHT_OF[self.heading],
        }

        for relative_direction, absolute_heading in relative_headings.items():
            cell = adjacent_cell(self.grid_position, absolute_heading)
            blocked = walls[relative_direction] or not is_inside_grid(cell)
            walls[relative_direction] = blocked
            self.mark_sensed_cell(absolute_heading, blocked)

        return walls, values

    # ------------------------------------------------
    # Wall-following decision
    # ------------------------------------------------

    def choose_heading(self, walls):
        """Apply the selected hand rule and return an absolute heading."""

        if FOLLOW_SIDE == "RIGHT":
            priorities = (
                ("right", RIGHT_OF[self.heading]),
                ("front", self.heading),
                ("left", LEFT_OF[self.heading]),
            )
        else:
            priorities = (
                ("left", LEFT_OF[self.heading]),
                ("front", self.heading),
                ("right", RIGHT_OF[self.heading]),
            )

        for relative_direction, heading in priorities:
            if not walls[relative_direction]:
                return heading, relative_direction

        return OPPOSITE_OF[self.heading], "back"

    # ------------------------------------------------
    # Movement
    # ------------------------------------------------

    def set_wheel_speeds(self, left_speed, right_speed):
        self.left_motor.setVelocity(left_speed)
        self.right_motor.setVelocity(right_speed)

    def stop(self):
        self.set_wheel_speeds(0.0, 0.0)

    def turn_towards_heading(self, target_heading):
        angle_error = normalise_angle(
            heading_to_angle(target_heading) - self.angle
        )
        if abs(angle_error) <= HEADING_TOLERANCE_RADIANS:
            self.stop()
            return True

        if angle_error > 0.0:
            self.set_wheel_speeds(-TURN_SPEED, TURN_SPEED)
        else:
            self.set_wheel_speeds(TURN_SPEED, -TURN_SPEED)
        return False

    def distance_to_cell_centre(self, cell):
        target_x, target_depth = grid_cell_to_world_position(cell)
        return math.hypot(
            target_x - self.world_position[0],
            target_depth - self.world_position[DEPTH_AXIS_INDEX],
        )

    def drive_to_cell(self, target_cell):
        """Drive to the target centre with a small pose-based correction."""

        if self.distance_to_cell_centre(target_cell) <= CELL_CENTRE_TOLERANCE_METRES:
            self.stop()
            return True

        target_x, target_depth = grid_cell_to_world_position(target_cell)
        target_angle = math.atan2(
            target_depth - self.world_position[DEPTH_AXIS_INDEX],
            target_x - self.world_position[0],
        )
        angle_error = normalise_angle(target_angle - self.angle)
        correction = clamp(
            STEERING_GAIN * angle_error,
            -MAX_STEERING_CORRECTION,
            MAX_STEERING_CORRECTION,
        )
        self.set_wheel_speeds(
            FORWARD_SPEED - correction,
            FORWARD_SPEED + correction,
        )
        return False

    # ------------------------------------------------
    # Terminal output
    # ------------------------------------------------

    def print_state(self, movement_state, target_cell, elapsed_time, values=None):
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
            f"World position: x={self.world_position[0]:.3f}, "
            f"{DEPTH_AXIS_NAME}={self.world_position[DEPTH_AXIS_INDEX]:.3f}",
            flush=True,
        )
        print(
            f"Grid position: {self.grid_position} | Heading: {self.heading}",
            flush=True,
        )
        print(
            f"Rule: {FOLLOW_SIDE}-hand | State: {movement_state} | "
            f"Target: {target_cell}",
            flush=True,
        )
        if values is not None:
            print(
                "Sensors: "
                f"left={values['left']:.1f}, "
                f"front={values['front']:.1f}, "
                f"right={values['right']:.1f}",
                flush=True,
            )
        print(f"Elapsed time: {elapsed_time:.2f} seconds", flush=True)


# ----------------------------------------------------
# Main reactive state machine
# ----------------------------------------------------

def main():
    global FOLLOW_SIDE
    if FOLLOW_SIDE not in ("RIGHT", "LEFT"):
        raise ValueError('FOLLOW_SIDE must be either "RIGHT" or "LEFT".')

    robot = WallFollowingRobot()
    start_time = robot.getTime()
    start_cell = robot.grid_position
    returning_to_start = False
    movement_state = "DECIDE"
    target_heading = None
    target_cell = None
    latest_values = None
    step_count = 0
    last_printed_cell = robot.grid_position

    print("Robot initialised", flush=True)
    print(f"Algorithm: {FOLLOW_SIDE.lower()}-hand wall following", flush=True)
    robot.print_state(movement_state, target_cell, 0.0)

    while robot.step(robot.timestep) != -1:
        step_count += 1
        robot.update_pose()

        if movement_state == "DECIDE":
            robot.mark_current_cell_travelled()
            walls, latest_values = robot.sense_and_map()
            target_heading, relative_choice = robot.choose_heading(walls)
            target_cell = adjacent_cell(robot.grid_position, target_heading)
            movement_state = "TURN"
            print(
                f"\nWall-follow decision: {relative_choice} -> "
                f"{target_heading}, target {target_cell}",
                flush=True,
            )

        elif movement_state == "TURN":
            if robot.turn_towards_heading(target_heading):
                movement_state = "DRIVE"

        elif movement_state == "DRIVE":
            walls, latest_values = robot.read_walls()

            if walls["front"]:
                robot.stop()
                movement_state = "DECIDE"
                target_heading = None
                target_cell = None

            elif robot.drive_to_cell(target_cell):
                robot.update_pose()
                robot.mark_current_cell_travelled()

                if (
                    robot.grid_position == FINISH_CELL
                    and not returning_to_start
                ):
                    robot.stop()
                    elapsed_time = robot.getTime() - start_time
                    print(
                        f"\nFinish reached in {elapsed_time:.2f} seconds. "
                        f"Returning to {start_cell}.",
                        flush=True,
                    )
                    robot.print_state(
                        "RETURNING",
                        None,
                        elapsed_time,
                        latest_values,
                    )

                    returning_to_start = True
                    
                    FOLLOW_SIDE = "LEFT"
                    movement_state = "DECIDE"
                    target_heading = None
                    target_cell = None
                    continue

                if (
                    robot.grid_position == start_cell
                    and returning_to_start
                ):
                    robot.stop()
                    elapsed_time = robot.getTime() - start_time
                    print(
                        f"\nStart cell {start_cell} reached in "
                        f"{elapsed_time:.2f} seconds.",
                        flush=True,
                    )
                    robot.print_state(
                        "FINISHED",
                        None,
                        elapsed_time,
                        latest_values,
                    )
                    break

                movement_state = "DECIDE"
                target_heading = None
                target_cell = None

        should_print = (
            robot.grid_position != last_printed_cell
            or step_count % LOG_EVERY_STEPS == 0
        )
        if should_print:
            elapsed_time = robot.getTime() - start_time
            robot.print_state(
                movement_state,
                target_cell,
                elapsed_time,
                latest_values,
            )
            last_printed_cell = robot.grid_position


if __name__ == "__main__":
    main()
