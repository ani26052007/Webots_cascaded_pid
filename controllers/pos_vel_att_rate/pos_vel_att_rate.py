from controller import Robot
import numpy as np
from collections import deque
import matplotlib.pyplot as plt

class LowPassFilter:
    def __init__(self, alpha=0.3):
        self.alpha = alpha
        self.prev_value = None
    
    def update(self, new_value):
        if self.prev_value is None:
            self.prev_value = new_value
        self.prev_value = self.alpha * new_value + (1 - self.alpha) * self.prev_value
        return self.prev_value
    
    def reset(self):
        self.prev_value = None

class PID:
    def __init__(self, kp, ki, kd, beta=None, output_limits=None, integrator_limits=None, 
                 derivative_on_measurement=False):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.beta = beta if beta else 0.3
        self.output_limits = output_limits
        self.integrator_limits = integrator_limits
        self.derivative_on_measurement = derivative_on_measurement
        
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_measurement = None
        self.d_filter = LowPassFilter(self.beta)

    def update(self, error, dt, measurement=None):
        p = self.kp * error
        
        self.integral += error * dt
        if self.integrator_limits:
            self.integral = np.clip(self.integral, self.integrator_limits[0], self.integrator_limits[1])
        i = self.ki * self.integral
        
        if self.derivative_on_measurement and measurement is not None:
            if self.prev_measurement is not None and dt > 0:
                d_raw = -self.kd * (measurement - self.prev_measurement) / dt
                d = self.d_filter.update(d_raw)
            else:
                d = 0.0
            self.prev_measurement = measurement
        else:
            if dt > 0:
                d_raw = self.kd * (error - self.prev_error) / dt
                d = self.d_filter.update(d_raw)
            else:
                d = 0.0
        
        self.prev_error = error
        output = p + i + d
        if self.output_limits:
            output = np.clip(output, self.output_limits[0], self.output_limits[1])
        return output
    
    def reset(self):
        self.integral, self.prev_error, self.prev_measurement = 0.0, 0.0, None
        self.d_filter.reset()

class PositionPlot:
    def __init__(self, dt, window=10.0):
        self.dt = dt
        self.max_len = int(window / dt)
        self.t_live = deque(maxlen=self.max_len)
        self.positions = {ax: {'target': deque(maxlen=self.max_len), 'meas': deque(maxlen=self.max_len)} 
                         for ax in ['x', 'y', 'z']}
        self.full_t, self.full_data = [], {ax: {'target': [], 'meas': []} for ax in ['x', 'y', 'z']}

        self.fig, self.ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        self.lines = {}
        colors, labels = ['r', 'g', 'b'], ['X (East)', 'Y (North)', 'Z (Up)']
        
        for i, (axis, label) in enumerate(zip(['x', 'y', 'z'], labels)):
            self.lines[axis+'_target'], = self.ax[i].plot([], [], colors[i]+'--', label=f'Target {label}')
            self.lines[axis+'_meas'], = self.ax[i].plot([], [], colors[i]+'-', label=f'Actual {label}')
            self.ax[i].legend(loc='upper right')
            self.ax[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.ion()
        plt.show()
        self.time = 0.0

    def update(self, target_pos, meas_pos):
        self.time += self.dt
        self.t_live.append(self.time)
        self.full_t.append(self.time)
        for axis in ['x', 'y', 'z']:
            self.positions[axis]['target'].append(target_pos[axis])
            self.positions[axis]['meas'].append(meas_pos[axis])
            self.full_data[axis]['target'].append(target_pos[axis])
            self.full_data[axis]['meas'].append(meas_pos[axis])
            self.lines[axis+'_target'].set_data(self.t_live, self.positions[axis]['target'])
            self.lines[axis+'_meas'].set_data(self.t_live, self.positions[axis]['meas'])
        for a in self.ax:
            a.relim()
            a.autoscale_view()
        plt.pause(0.0001)

    def show_final(self):
        plt.ioff()
        plt.close(self.fig)
        fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
        for i, (axis, label) in enumerate(zip(['x', 'y', 'z'], ['X (East)', 'Y (North)', 'Z (Altitude)'])):
            axes[i].plot(self.full_t, self.full_data[axis]['target'], 'k--', label='Target')
            axes[i].plot(self.full_t, self.full_data[axis]['meas'], label='Measured')
            axes[i].set_title(f"Final {label} Position")
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

robot = Robot()
timestep = int(robot.getBasicTimeStep())
dt = timestep / 1000.0

motors = [robot.getDevice(name) for name in ["front left propeller", "front right propeller", "rear left propeller", "rear right propeller"]]
for m in motors:
    m.setPosition(float('inf'))
    m.setVelocity(0.0)

gps, imu, gyro = robot.getDevice("gps"), robot.getDevice("inertial unit"), robot.getDevice("gyro")
for s in [gps, imu, gyro]: s.enable(timestep)

roll_filter, pitch_filter, yaw_filter = LowPassFilter(0.3), LowPassFilter(0.3), LowPassFilter(0.3)

# --- CASCADED CONTROLLER LAYERS ---

# Layer 1: Position Loop (Outer) - Calculates desired World-Frame Velocity
pid_pos_x = PID(0.8, 0.02, 1, 0.5, (-0.8, 0.8), (-0.15, 0.15), True)
pid_pos_y = PID(1, 0.02, 0.8, 0.5, (-0.8, 0.8), (-0.15, 0.15), True)
pid_pos_z = PID(1.5, 0.8, 1.5, 0.5, (-0.8, 0.8), (-0.3, 0.3), True)

# Layer 2: Velocity Loop - Calculates desired Body-Frame Acceleration (Tilt)
pid_vel_x = PID(5.0, 0.2, 2.0, 0.4, (-0.35, 0.35), (-0.04, 0.04), True)
pid_vel_y = PID(5.0, 0.2, 2.0, 0.4, (-0.35, 0.35), (-0.04, 0.04), True)
pid_vel_z = PID(18.0, 2.5, 8.0, 0.5, (-25, 25), (-4, 4), True)

# Layer 3: Attitude Loop - Translates Tilt angles to Rotation Rates
pid_att_roll  = PID(1.5, 0.3, 0.6, 0.5, (-0.8, 0.8), (-0.2, 0.2), False)
pid_att_pitch = PID(5, 0.1, 0.2, 0.7, (-0.8, 0.8), (-0.2, 0.2), True)
pid_att_yaw   = PID(3, 0.05, 1.2, 0.6, (-0.5, 0.5), (-0.1, 0.1), True)

# Layer 4: Rate Loop (Inner) - Fastest corrections for Motor Output
pid_roll_rate  = PID(-1.5, -0.05, -0.15, 0.3, (-100, 100), (-5, 5))
pid_pitch_rate = PID(-1.5, -0.05, -0.15, 0.3, (-100, 100), (-5, 5))
pid_yaw_rate   = PID(0.8, 0.02, 0.1, 0.3, (-100, 100), (-5, 5))

K_VERTICAL_THRUST, DRONE_MASS, g = 68.5, 1.3, 9.81
MIXING_MATRIX = np.array([[1, -1, 1, -1], [1, 1, 1, 1], [1, -1, -1, 1], [1, 1, -1, -1]])
MOTOR_DIRECTIONS = np.array([1, -1, -1, 1])

plotter, velocity = PositionPlot(dt), {'x': 0.0, 'y': 0.0, 'z': 0.0}

while robot.step(timestep) != -1:
    if robot.getTime() > 60.0: break
    
    pos = gps.getValues()
    roll_raw, pitch_raw, yaw_raw = imu.getRollPitchYaw()
    r_rate, p_rate, y_rate = gyro.getValues()
    roll, pitch, yaw = roll_filter.update(roll_raw), pitch_filter.update(pitch_raw), yaw_filter.update(yaw_raw)
    
    gps_speed = gps.getSpeedVector()
    velocity['x'], velocity['y'], velocity['z'] = gps_speed[0], gps_speed[1], gps_speed[2]

    # Trajectory logic (Square Pattern)
    time = robot.getTime()
    if time < 10.0: target_x, target_y, target_z = 0, 0, 1.0
    elif time < 20.0: target_x, target_y, target_z = 2.0, 0.0, 1.0
    elif time < 32.0: target_x, target_y, target_z = 2.0, 2.0, 1.0
    elif time < 44.0: target_x, target_y, target_z = 0.0, 2.0, 1.0
    elif time < 56.0: target_x, target_y, target_z = 0.0, 0.0, 1.0
    else: target_x, target_y, target_z = 0.0, 0.0, 1.0

    # 1. Position to Velocity Targets
    target_vx_world = pid_pos_x.update(target_x - pos[0], dt, measurement=pos[0])
    target_vy_world = pid_pos_y.update(target_y - pos[1], dt, measurement=pos[1])
    target_vz = pid_pos_z.update(target_z - pos[2], dt, measurement=pos[2])

    # 2. Velocity to Body-Frame Tilt
    cy, sy = np.cos(yaw), np.sin(yaw)
    e_vx_body = cy * (target_vx_world - velocity['x']) + sy * (target_vy_world - velocity['y'])
    e_vy_body = -sy * (target_vx_world - velocity['x']) + cy * (target_vy_world - velocity['y'])
    
    ax_body = pid_vel_x.update(e_vx_body, dt)
    ay_body = pid_vel_y.update(e_vy_body, dt)
    az = pid_vel_z.update(target_vz - velocity['z'], dt, measurement=velocity['z'])
    
    # 3. Acceleration to Target Angles
    target_pitch, target_roll = np.arctan2(ax_body, g), np.arctan2(-ay_body, g)
    thrust = np.clip(K_VERTICAL_THRUST + DRONE_MASS * az, 0, 600)

    yaw_err = 0.0 - yaw
    while yaw_err > np.pi: yaw_err -= 2 * np.pi
    while yaw_err < -np.pi: yaw_err += 2 * np.pi

    # 4. Attitude to Desired Rates
    des_rates = {
        'roll':  pid_att_roll.update(target_roll - roll, dt, measurement=roll),
        'pitch': pid_att_pitch.update(target_pitch - pitch, dt, measurement=pitch),
        'yaw':   pid_att_yaw.update(yaw_err, dt)
    }

    # 5. Rates to Motor Input
    u_roll  = pid_roll_rate.update(des_rates['roll'] - r_rate, dt)
    u_pitch = pid_pitch_rate.update(des_rates['pitch'] - p_rate, dt)
    u_yaw   = pid_yaw_rate.update(des_rates['yaw'] - y_rate, dt)

    motor_velocities = (MIXING_MATRIX @ np.array([thrust, u_roll, u_pitch, u_yaw])) * MOTOR_DIRECTIONS
    for i, m in enumerate(motors):
        m.setVelocity(np.clip(motor_velocities[i], -576, 576))

    plotter.update({'x': target_x, 'y': target_y, 'z': target_z}, {'x': pos[0], 'y': pos[1], 'z': pos[2]})

plotter.show_final()
