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
from controller import Robot


ALGORITHM_NAME = "astar"

ALGORITHMS = {
    "astar": AStarAlgorithm,
    "wavefront": WavefrontAlgorithm,
}


class Robot(Robot):
    """Wrapper around the Webots e-puck."""

    def __init__(self):
        super().__init__()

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
        self.grid_position = (0, 0)
        self.heading = "N"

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

    # ----------------------------------------------------
    # Motor functions
    # ----------------------------------------------------

    def set_wheel_speeds(self, left_speed, right_speed):
        """Set wheel speeds."""

        self.left_motor.setVelocity(left_speed)
        self.right_motor.setVelocity(right_speed)

    def stop(self):
        self.set_wheel_speeds(0.0, 0.0)

    # ----------------------------------------------------
    # Update
    # ----------------------------------------------------

    def update(self):
        """Read sensors and update robot state."""

        sensor_values = self.read_distance_sensors()
        encoder_values = self.read_encoders()

        return sensor_values, encoder_values


def main():

    robot = Robot()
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

    while robot.step(robot.timestep) != -1:

        sensor_values, encoder_values = robot.update()
        left_speed, right_speed = algorithm.update(
            robot=robot,
            sensor_values=sensor_values,
            encoder_values=encoder_values,
        )

        robot.set_wheel_speeds(left_speed, right_speed)


if __name__ == "__main__":
    main()