"""Wavefront grid navigation algorithm."""

from collections import deque


OBSTACLE = "1"
DIRECTION_OFFSETS = {
    "N": (-1, 0),
    "E": (0, 1),
    "S": (1, 0),
    "W": (0, -1),
}


def is_inside_grid(grid, cell):
    row, col = cell
    return 0 <= row < len(grid) and 0 <= col < len(grid[0])


def is_blocked(grid, cell):
    row, col = cell
    return grid[row][col] == OBSTACLE


def neighbours(grid, cell):
    row, col = cell

    for row_offset, col_offset in DIRECTION_OFFSETS.values():
        next_cell = row + row_offset, col + col_offset

        if is_inside_grid(grid, next_cell) and not is_blocked(grid, next_cell):
            yield next_cell


def desired_heading(current_cell, next_cell):
    row_delta = next_cell[0] - current_cell[0]
    col_delta = next_cell[1] - current_cell[1]

    if row_delta < 0:
        return "N"
    if row_delta > 0:
        return "S"
    if col_delta > 0:
        return "E"
    return "W"


def turn_direction(current_heading, target_heading):
    headings = ["N", "E", "S", "W"]
    current_index = headings.index(current_heading)
    target_index = headings.index(target_heading)
    clockwise_steps = (target_index - current_index) % len(headings)

    if clockwise_steps == 0:
        return "straight"
    if clockwise_steps == 1:
        return "right"
    if clockwise_steps == 3:
        return "left"
    return "back"


class WavefrontAlgorithm:
    """Wavefront planner with a simple heading-aware path follower."""

    name = "Wavefront"

    def __init__(self):
        self.max_speed = 6.28
        self.cruise_speed = 0.40 * self.max_speed
        self.turn_speed = 0.30 * self.max_speed
        self.path = []

    def plan(self, grid, start, finish):
        """Plan a path from start to finish by expanding from the finish."""

        frontier = deque([finish])
        distances = {finish: 0}

        while frontier:
            current = frontier.popleft()

            for next_cell in neighbours(grid, current):
                if next_cell not in distances:
                    distances[next_cell] = distances[current] + 1
                    frontier.append(next_cell)

        if start not in distances:
            self.path = []
            return self.path

        path = [start]
        current = start

        while current != finish:
            next_cell = min(
                neighbours(grid, current),
                key=lambda cell: distances.get(cell, float("inf")),
            )

            if distances.get(next_cell, float("inf")) >= distances[current]:
                self.path = []
                return self.path

            path.append(next_cell)
            current = next_cell

        self.path = path
        return self.path

    def update(self, robot, sensor_values, encoder_values):
        """Return left and right wheel speeds for the current timestep."""

        finish_cell = getattr(robot, "finish_cell", (0, 0))

        if robot.grid_position == finish_cell:
            return 0.0, 0.0

        while self.path and self.path[0] != robot.grid_position:
            self.path.pop(0)

        if len(self.path) < 2:
            return 0.0, 0.0

        target_heading = desired_heading(robot.grid_position, self.path[1])
        turn = turn_direction(robot.heading, target_heading)

        if turn == "straight":
            return self.cruise_speed, self.cruise_speed
        if turn == "left":
            return -self.turn_speed, self.turn_speed
        if turn == "right":
            return self.turn_speed, -self.turn_speed

        return self.turn_speed, -self.turn_speed
