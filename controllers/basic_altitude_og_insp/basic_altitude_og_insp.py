from controller import Robot
import numpy as np

robot = Robot()
timestep = int(robot.getBasicTimeStep())
dt = timestep / 1000.0

motor_names = ["front left propeller", "front right propeller", 
                "rear left propeller", "rear right propeller"]
motors = [robot.getDevice(name) for name in motor_names]

for m in motors:
    m.setPosition(float('inf'))
    m.setVelocity(1.0)

gps = robot.getDevice("gps")
gps.enable(timestep)
imu = robot.getDevice("inertial unit")
imu.enable(timestep)
gyro = robot.getDevice("gyro")
gyro.enable(timestep)

K_VERTICAL_THRUST = 68.5
K_VERTICAL_OFFSET = 0.6

K_VERTICAL_P, K_VERTICAL_D = 4.0, 3.0
K_ROLL_P, K_PITCH_P = 50.0, 30.0

MIXING_MATRIX = np.array([
    [1, -1,  1, -1],
    [1,  1,  1,  1],
    [1, -1, -1,  1],
    [1,  1, -1, -1]
])

MOTOR_DIRECTIONS = np.array([1, -1, -1, 1])

target_altitude = 1.0
prev_position = np.zeros(3)

start_time = robot.getTime()
while robot.step(timestep) != -1:
    if robot.getTime() - start_time > 1.0:
        break

print(f"Taking off to {target_altitude} meters...")

while robot.step(timestep) != -1:
    time = robot.getTime()
    
    roll, pitch, yaw = imu.getRollPitchYaw()
    position = np.array(gps.getValues())
    altitude = position[2]
    roll_velocity, pitch_velocity, yaw_velocity = gyro.getValues()
    
    if time > start_time + 1.0:
        velocity = (position - prev_position) / dt
        vertical_velocity = velocity[2]
    else:
        vertical_velocity = 0.0
    
    prev_position = position.copy()
    
    roll_input = K_ROLL_P * np.clip(roll, -1.0, 1.0) + roll_velocity
    pitch_input = K_PITCH_P * np.clip(pitch, -1.0, 1.0) + pitch_velocity
    
    alt_error = target_altitude - altitude + K_VERTICAL_OFFSET
    clamped_error = np.clip(alt_error, -1.0, 1.0)
    
    vertical_input = K_VERTICAL_P * (clamped_error**3) - K_VERTICAL_D * vertical_velocity
    
    control_vector = np.array([
        K_VERTICAL_THRUST + vertical_input,
        roll_input,
        pitch_input,
        0.0
    ])
    
    motor_velocities = (MIXING_MATRIX @ control_vector) * MOTOR_DIRECTIONS
    
    for i, motor in enumerate(motors):
        motor.setVelocity(motor_velocities[i])
    
    if int(time * 10) % 10 == 0:
        print(f"Time: {time:.1f}s | Alt: {altitude:.2f}m | Tilt: {np.degrees(max(abs(roll), abs(pitch))):.1f}°")
