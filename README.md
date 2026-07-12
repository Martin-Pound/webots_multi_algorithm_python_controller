# Webots E-puck Pathfinding

This project contains a Webots simulation for an e-puck robot that navigates an 8x8 grid arena using grid-based pathfinding. The controller maps travelled cells, detects obstacles with the front proximity sensors, replans when a blocked cell is found, and prints the robot state during the run.

## Project Structure

```text
controllers/main/main.py                 Main Webots robot controller
controllers/main/algorithms/astar.py     A* path planner
controllers/main/algorithms/wavefront.py Wavefront path planner
controllers/main/algorithms/breadth_first_search.py
controllers/main/algorithms/depth_first_search.py
worlds/EoMA_PathFinding_GroupA.wbt       Webots world file
```

## Requirements

- Webots
- Python support in Webots

The controller uses Webots' built-in `controller` Python module, so it should be run from Webots rather than directly with a normal Python interpreter.

## Running the Simulation

1. Open Webots.
2. Open `worlds/EoMA_PathFinding_GroupA.wbt`.
3. Start the simulation.
4. Watch the console output for the occupancy grid, robot position, planned path, heading, and elapsed time.

The robot first plans a route to the finish cell, then returns to the configured return cell.

## Selecting an Algorithm

The active planner is selected in `controllers/main/main.py`:

```python
ALGORITHM_NAME = "wavefront"
```

Available values are:

- `wavefront`
- `astar`
- `bfs`
- `dfs`

After changing the value, reload or restart the Webots simulation.

## Grid Symbols

The controller prints an 8x8 map in the console:

- `?` unknown cell
- `0` known free cell
- `1` blocked cell
- `F` finish cell
- `^`, `>`, `v`, `<` robot position and heading

## Main Configuration

Key settings are defined near the top of `controllers/main/main.py`, including:

- `GRID_ROWS` and `GRID_COLS`
- `FINISH_CELL`
- `RETURN_CELL`
- `FRONT_OBSTACLE_THRESHOLD`
- `FORWARD_SPEED`
- `TURN_SPEED`

These can be tuned to adjust the arena mapping, obstacle detection, and robot movement behaviour.
