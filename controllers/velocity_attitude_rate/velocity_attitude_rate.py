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
        
        # Derivative on Measurement (D-on-M) prevents "derivative kick" when targets change abruptly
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
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_measurement = None
        self.d_filter.reset()

class VelocityPlot:
    def __init__(self, dt, window=10.0):
        self.dt = dt
        self.max_len = int(window / dt)
        self.t_live = deque(maxlen=self.max_len)
        self.velocities = {ax: {'target': deque(maxlen=self.max_len), 
                               'meas': deque(maxlen=self.max_len)} 
                          for ax in ['vx', 'vy', 'vz']}
        self.full_t = []
        self.full_data = {ax: {'target': [], 'meas': []} for ax in ['vx', 'vy', 'vz']}

        self.fig, self.ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        self.lines = {}
        colors = ['r', 'g', 'b']
        labels = ['X (East)', 'Y (North)', 'Z (Up)']
        
        for i, (axis, label) in enumerate(zip(['vx', 'vy', 'vz'], labels)):
            self.lines[axis+'_target'], = self.ax[i].plot([], [], colors[i]+'--', linewidth=2, label=f'Target {label}')
            self.lines[axis+'_meas'], = self.ax[i].plot([], [], colors[i]+'-', linewidth=1.5, label=f'Actual {label}')
            self.ax[i].legend(loc='upper right')
            self.ax[i].set_ylabel('Velocity (m/s)')
            self.ax[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.ion()
        plt.show()
        self.time = 0.0

    def update(self, target_vel, meas_vel):
        self.time += self.dt
        self.t_live.append(self.time)
        self.full_t.append(self.time)
        for axis in ['vx', 'vy', 'vz']:
            self.velocities[axis]['target'].append(target_vel[axis])
            self.velocities[axis]['meas'].append(meas_vel[axis])
            self.full_data[axis]['target'].append(target_vel[axis])
            self.full_data[axis]['meas'].append(meas_vel[axis])
            self.lines[axis+'_target'].set_data(self.t_live, self.velocities[axis]['target'])
            self.lines[axis+'_meas'].set_data(self.t_live, self.velocities[axis]['meas'])
        for a in self.ax:
            a.relim()
            a.autoscale_view()
        plt.pause(0.0001)

    def show_final(self):
        plt.ioff()
        plt.close(self.fig)
        fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
        labels = ['X (East)', 'Y (North)', 'Z (Up)']
        for i, (axis, label) in enumerate(zip(['vx', 'vy', 'vz'], labels)):
            axes[i].plot(self.full_t, self.full_data[axis]['target'], 'k--', linewidth=2, label='Target')
            axes[i].plot(self.full_t, self.full_data[axis]['meas'], label='Measured', linewidth=1.5)
            axes[i].set_title(f"Final {label} Velocity Tracking")
            axes[i].set_ylabel("Velocity (m/s)")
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

# 1. INNER RATE LOOP: Reacts to high-speed gyro data to stabilize the platform
pid_roll_rate  = PID(-1.5, -0.05, -0.15, 0.3, (-100, 100), (-5, 5))
pid_pitch_rate = PID(-1.5, -0.05, -0.15, 0.3, (-100, 100), (-5, 5))
pid_yaw_rate   = PID(0.8, 0.02, 0.1, 0.3, (-100, 100), (-5, 5))

# 2. ATTITUDE LOOP: Translates tilt errors into desired rotation rates
pid_att_roll  = PID(1.5, 0.3, 0.6, 0.5, (-0.8, 0.8), (-0.2, 0.2))
pid_att_pitch = PID(5, 0.1, 0.2, 0.7, (-0.8, 0.8), (-0.2, 0.2), True)
pid_att_yaw   = PID(3, 0.05, 1.2, 0.6, (-0.5, 0.5), (-0.1, 0.1), True)

# 3. VELOCITY LOOP: Translates horizontal velocity errors into desired tilt angles
pid_vel_x = PID(8.5, 0.45, 2.8, 0.35, (-0.5, 0.5), (-0.06, 0.06), True)
pid_vel_y = PID(8.5, 0.35, 2.5, 0.35, (-0.5, 0.5), (-0.06, 0.06), True)
pid_vel_z = PID(20.0, 3.0, 10.0, 0.5, (-30, 30), (-5, 5), True)

K_VERTICAL_THRUST, DRONE_MASS, g = 68.5, 1.3, 9.81
MIXING_MATRIX = np.array([[1, -1, 1, -1], [1, 1, 1, 1], [1, -1, -1, 1], [1, 1, -1, -1]])
MOTOR_DIRECTIONS = np.array([1, -1, -1, 1])

plotter = VelocityPlot(dt)
velocity = {'x': 0.0, 'y': 0.0, 'z': 0.0}

try:
    while robot.step(timestep) != -1:
        if robot.getTime() > 50.0: break
            
        pos = gps.getValues()
        roll_raw, pitch_raw, yaw_raw = imu.getRollPitchYaw()
        r_rate, p_rate, y_rate = gyro.getValues()
        
        roll, pitch, yaw = roll_filter.update(roll_raw), pitch_filter.update(pitch_raw), yaw_filter.update(yaw_raw)

        gps_speed = gps.getSpeedVector()
        velocity['x'], velocity['y'], velocity['z'] = gps_speed[0], gps_speed[1], gps_speed[2]

        time = robot.getTime()
        # Velocity Step Testing Logic
        if time < 10.0: target_vx, target_vy, target_vz, phase = 0.0, 0.0, 0.0, "HOVER"
        elif 10.0 <= time < 15.0: target_vx, target_vy, target_vz, phase = 1.0, 0.0, 0.0, "X_STEP"
        elif 15.0 <= time < 20.0: target_vx, target_vy, target_vz, phase = 0.0, 0.0, 0.0, "X_RETURN"
        elif 20.0 <= time < 25.0: target_vx, target_vy, target_vz, phase = 0.0, 1.0, 0.0, "Y_STEP"
        elif 25.0 <= time < 30.0: target_vx, target_vy, target_vz, phase = 0.0, 0.0, 0.0, "Y_RETURN"
        elif 30.0 <= time < 35.0: target_vx, target_vy, target_vz, phase = 0.7, 0.7, 0.0, "XY_DIAGONAL"
        elif 35.0 <= time < 40.0: target_vx, target_vy, target_vz, phase = 0.0, 0.0, 0.0, "XY_RETURN"
        elif 40.0 <= time < 45.0: target_vx, target_vy, target_vz, phase = 0.0, 0.0, 0.5, "Z_CLIMB"
        elif 45.0 <= time < 50.0: target_vx, target_vy, target_vz, phase = 0.0, 0.0, -0.3, "Z_DESCEND"
        else: target_vx, target_vy, target_vz, phase = 0.0, 0.0, 0.0, "FINAL_HOVER"

        # Transform World-Frame errors to Body-Frame (Drone's perspective) using Yaw
        e_vx_world, e_vy_world, e_vz = target_vx - velocity['x'], target_vy - velocity['y'], target_vz - velocity['z']
        cy, sy = np.cos(yaw), np.sin(yaw)
        e_vx_body = cy * e_vx_world + sy * e_vy_world
        e_vy_body = -sy * e_vx_world + cy * e_vy_world
        
        ax_body = pid_vel_x.update(e_vx_body, dt, measurement=velocity['x'])
        ay_body = pid_vel_y.update(e_vy_body, dt, measurement=velocity['y'])
        az = pid_vel_z.update(e_vz, dt, measurement=velocity['z'])
        
        thrust = K_VERTICAL_THRUST + DRONE_MASS * az
        target_pitch, target_roll, target_yaw = np.arctan2(ax_body, g), np.arctan2(-ay_body, g), 0.0

        # Attitude Controller
        roll_err, pitch_err, yaw_err = target_roll - roll, target_pitch - pitch, target_yaw - yaw
        while yaw_err > np.pi: yaw_err -= 2 * np.pi
        while yaw_err < -np.pi: yaw_err += 2 * np.pi

        des_rates = {
            'roll':  pid_att_roll.update(roll_err, dt, measurement=roll),
            'pitch': pid_att_pitch.update(pitch_err, dt, measurement=pitch),
            'yaw':   pid_att_yaw.update(yaw_err, dt)
        }

        # Rate Controller
        u_roll  = pid_roll_rate.update(des_rates['roll'] - r_rate, dt)
        u_pitch = pid_pitch_rate.update(des_rates['pitch'] - p_rate, dt)
        u_yaw   = pid_yaw_rate.update(des_rates['yaw'] - y_rate, dt)

        motor_velocities = (MIXING_MATRIX @ np.array([thrust, u_roll, u_pitch, u_yaw])) * MOTOR_DIRECTIONS
        for i, m in enumerate(motors):
            m.setVelocity(np.clip(motor_velocities[i], -576, 576))

        plotter.update({'vx': target_vx, 'vy': target_vy, 'vz': target_vz}, {'vx': velocity['x'], 'vy': velocity['y'], 'vz': velocity['z']})
        
except KeyboardInterrupt:
    print("\nSimulation interrupted")

plotter.show_final()
