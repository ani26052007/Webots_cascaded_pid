from controller import Robot
import numpy as np

# Initialize Robot
robot = Robot()
timestep = int(robot.getBasicTimeStep())
dt = timestep / 1000.0

# Motors
front_left_motor = robot.getDevice("front left propeller")
front_right_motor = robot.getDevice("front right propeller")
rear_left_motor = robot.getDevice("rear left propeller")
rear_right_motor = robot.getDevice("rear right propeller")
motors = [front_left_motor, front_right_motor, rear_left_motor, rear_right_motor]

for m in motors:
    m.setPosition(float('inf'))
    m.setVelocity(1.0)

# Sensors
gps = robot.getDevice("gps")
gps.enable(timestep)
imu = robot.getDevice("inertial unit")
imu.enable(timestep)
gyro = robot.getDevice("gyro")
gyro.enable(timestep)

# === CONSTANTS ===
K_VERTICAL_THRUST = 68.5
K_VERTICAL_OFFSET = 0.6
K_VERTICAL_P = 4.0
K_VERTICAL_D = 3.0
K_ROLL_P = 50.0
K_PITCH_P = 30.0

# Standard mixer (pure physics, no motor directions yet)
MIXING_MATRIX = np.array([
    [1, -1,  1, -1],  # Front Left:  thrust - roll + pitch - yaw
    [1,  1,  1,  1],  # Front Right: thrust + roll + pitch + yaw
    [1, -1, -1,  1],  # Rear Left:   thrust - roll - pitch + yaw
    [1,  1, -1, -1]   # Rear Right:  thrust + roll - pitch - yaw
])

# Motor direction corrections from PROTO file
# FL: +0.00026, FR: -0.00026, RL: -0.00026, RR: +0.00026
MOTOR_DIRECTIONS = np.array([1, -1, -1, 1])

# Variables
target_altitude = 1.0
prev_position = np.zeros(3)

print("Starting drone with corrected motor configuration...")

# Wait 1 second before starting
start_time = robot.getTime()
while robot.step(timestep) != -1:
    if robot.getTime() - start_time > 1.0:
        break

print(f"Drone initialized. Taking off to {target_altitude} meters...")

# Main loop
while robot.step(timestep) != -1:
    time = robot.getTime()
    
    # === READ SENSORS ===
    rpy = np.array(imu.getRollPitchYaw())
    roll, pitch, yaw = rpy
    
    position = np.array(gps.getValues())
    altitude = position[2]
    
    gyro_values = np.array(gyro.getValues())
    roll_velocity, pitch_velocity, yaw_velocity = gyro_values
    
    # Calculate velocities
    if time > start_time + 1.0:
        velocity = (position - prev_position) / dt
        vertical_velocity = velocity[2]
    else:
        velocity = np.zeros(3)
        vertical_velocity = 0.0
    
    prev_position = position.copy()
    
    # === COMPUTE CONTROL INPUTS ===
    roll_input = K_ROLL_P * np.clip(roll, -1.0, 1.0) + roll_velocity
    pitch_input = K_PITCH_P * np.clip(pitch, -1.0, 1.0) + pitch_velocity
    yaw_input = 0.0
    
    altitude_error = target_altitude - altitude + K_VERTICAL_OFFSET
    clamped_altitude_error = np.clip(altitude_error, -1.0, 1.0)
    vertical_input = K_VERTICAL_P * clamped_altitude_error**3 - K_VERTICAL_D * vertical_velocity
    
    # === MOTOR MIXING ===
    control_vector = np.array([
        K_VERTICAL_THRUST + vertical_input,
        roll_input,
        pitch_input,
        yaw_input
    ])
    
    # Mix and apply motor directions
    motor_inputs = MIXING_MATRIX @ control_vector
    motor_velocities = motor_inputs * MOTOR_DIRECTIONS
    
    # === APPLY TO MOTORS ===
    for i, motor in enumerate(motors):
        motor.setVelocity(motor_velocities[i])
    
    # === DEBUG OUTPUT ===
    if int(time * 10) % 10 == 0:
        tilt = np.linalg.norm(rpy[:2])
        print(f"T:{time:.1f}s R:{np.degrees(roll):6.1f}° P:{np.degrees(pitch):6.1f}° " +
              f"Alt:{altitude:.3f}m→{target_altitude:.1f}m Vz:{vertical_velocity:+.2f}m/s " +
              f"Tilt:{np.degrees(tilt):.1f}°")