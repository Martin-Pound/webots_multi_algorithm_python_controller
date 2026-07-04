"""A* grid navigation algorithm."""

from heapq import heappop, heappush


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


def manhattan_distance(cell, finish):
    return abs(cell[0] - finish[0]) + abs(cell[1] - finish[1])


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


class AStarAlgorithm:
    """A* planner with a simple heading-aware path follower."""

    name = "A*"

    def __init__(self):
        self.max_speed = 6.28
        self.cruise_speed = 0.45 * self.max_speed
        self.turn_speed = 0.35 * self.max_speed
        self.path = []

    def plan(self, grid, start, finish):
        """Plan a path from start to finish through known free/unknown cells."""

        frontier = []
        heappush(frontier, (0, start))
        came_from = {start: None}
        cost_so_far = {start: 0}

        while frontier:
            _, current = heappop(frontier)

            if current == finish:
                break

            for next_cell in neighbours(grid, current):
                new_cost = cost_so_far[current] + 1

                if next_cell not in cost_so_far or new_cost < cost_so_far[next_cell]:
                    cost_so_far[next_cell] = new_cost
                    priority = new_cost + manhattan_distance(next_cell, finish)
                    heappush(frontier, (priority, next_cell))
                    came_from[next_cell] = current

        self.path = self.reconstruct_path(came_from, start, finish)
        return self.path

    def reconstruct_path(self, came_from, start, finish):
        """Return a start-to-finish path, or an empty list if no path exists."""

        if finish not in came_from:
            return []

        path = []
        current = finish

        while current is not None:
            path.append(current)
            current = came_from[current]

        path.reverse()

        if path and path[0] == start:
            return path

        return []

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
