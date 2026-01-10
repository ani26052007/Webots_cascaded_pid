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
        
        # Integral with Anti-Windup clamping
        self.integral += error * dt
        if self.integrator_limits:
            self.integral = np.clip(self.integral, self.integrator_limits[0], self.integrator_limits[1])
        i = self.ki * self.integral
        
        # Derivative-on-Measurement (D-on-M) prevents "derivative kick" during target changes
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

class AttitudePlot:
    def __init__(self, dt, window=10.0):
        self.dt = dt
        self.max_len = int(window / dt)
        self.t_live = deque(maxlen=self.max_len)
        self.angles = {ax: {'target': deque(maxlen=self.max_len), 'meas': deque(maxlen=self.max_len)} 
                      for ax in ['roll', 'pitch', 'yaw']}
        self.full_t, self.full_data = [], {ax: {'target': [], 'meas': []} for ax in ['roll', 'pitch', 'yaw']}

        self.fig, self.ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        self.lines = {}
        colors = ['r', 'g', 'b']
        
        for i, axis in enumerate(['roll', 'pitch', 'yaw']):
            self.lines[axis+'_target'], = self.ax[i].plot([], [], colors[i]+'--', label=f'Target {axis}')
            self.lines[axis+'_meas'], = self.ax[i].plot([], [], colors[i]+'-', label=f'Actual {axis}')
            self.ax[i].legend(loc='upper right')
            self.ax[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.ion()
        plt.show()
        self.time = 0.0

    def update(self, target_rpy, meas_rpy):
        self.time += self.dt
        self.t_live.append(self.time)
        self.full_t.append(self.time)
        for axis in ['roll', 'pitch', 'yaw']:
            t_deg, m_deg = np.degrees(target_rpy[axis]), np.degrees(meas_rpy[axis])
            self.angles[axis]['target'].append(t_deg)
            self.angles[axis]['meas'].append(m_deg)
            self.full_data[axis]['target'].append(t_deg)
            self.full_data[axis]['meas'].append(m_deg)
            self.lines[axis+'_target'].set_data(self.t_live, self.angles[axis]['target'])
            self.lines[axis+'_meas'].set_data(self.t_live, self.angles[axis]['meas'])
        for a in self.ax:
            a.relim()
            a.autoscale_view()
        plt.pause(0.0001)

    def show_final(self):
        plt.ioff()
        plt.close(self.fig)
        fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
        for i, axis in enumerate(['roll', 'pitch', 'yaw']):
            axes[i].plot(self.full_t, self.full_data[axis]['target'], 'k--', label='Target')
            axes[i].plot(self.full_t, self.full_data[axis]['meas'], label='Measured')
            axes[i].set_title(f"Final {axis.capitalize()} Tracking")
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

# Inner Rate Loop: High-speed rotation stabilization
pid_roll_rate  = PID(-1.5, -0.05, -0.15, 0.3, (-100, 100), (-5, 5))
pid_pitch_rate = PID(-1.5, -0.05, -0.15, 0.3, (-100, 100), (-5, 5))
pid_yaw_rate   = PID(0.8, 0.02, 0.1, 0.3, (-100, 100), (-5, 5))

# Outer Attitude Loop: Translates angle errors to rate commands
pid_att_roll  = PID(1.5, 0.3, 0.6, 0.5, (-0.8, 0.8), (-0.2, 0.2), False)
pid_att_pitch = PID(5, 0.1, 0.2, 0.7, (-0.8, 0.8), (-0.2, 0.2), True)
pid_att_yaw   = PID(3, 0.05, 1.2, 0.6, (-0.5, 0.5), (-0.1, 0.1), True)

TARGET_ALTITUDE, K_VERTICAL_THRUST = 1.0, 68.5
MIXING_MATRIX = np.array([[1, -1, 1, -1], [1, 1, 1, 1], [1, -1, -1, 1], [1, 1, -1, -1]])
MOTOR_DIRECTIONS = np.array([1, -1, -1, 1])

plotter, prev_z = AttitudePlot(dt), 0.0

try:
    while robot.step(timestep) != -1:
        if robot.getTime() > 50.0: break
            
        pos = gps.getValues()
        roll_raw, pitch_raw, yaw_raw = imu.getRollPitchYaw()
        r_rate, p_rate, y_rate = gyro.getValues()
        
        roll, pitch, yaw = roll_filter.update(roll_raw), pitch_filter.update(pitch_raw), yaw_filter.update(yaw_raw)

        # PD Altitude control
        v_z = (pos[2] - prev_z) / dt
        prev_z = pos[2]
        thrust = K_VERTICAL_THRUST + ((TARGET_ALTITUDE - pos[2]) * 20.0) - (v_z * 10.0)

        # Attitude Targets (Step Test)
        target_roll = np.radians(10.0) if 10.0 < robot.getTime() < 15.0 else 0.0
        target_pitch = np.radians(10.0) if 10.0 < robot.getTime() < 15.0 else 0.0
        target_yaw = np.radians(10.0) if 10.0 < robot.getTime() < 15.0 else 0.0
        
        yaw_err = target_yaw - yaw
        # Handle -180 to 180 degree jump to prevent rapid 360 spinning
        while yaw_err > np.pi: yaw_err -= 2 * np.pi
        while yaw_err < -np.pi: yaw_err += 2 * np.pi

        # Cascaded Step 1: Outer Loop
        des_rates = {
            'roll':  pid_att_roll.update(target_roll - roll, dt, measurement=roll),
            'pitch': pid_att_pitch.update(target_pitch - pitch, dt, measurement=pitch),
            'yaw':   pid_att_yaw.update(yaw_err, dt)
        }

        # Cascaded Step 2: Inner Loop
        u_roll  = pid_roll_rate.update(des_rates['roll'] - r_rate, dt)
        u_pitch = pid_pitch_rate.update(des_rates['pitch'] - p_rate, dt)
        u_yaw   = pid_yaw_rate.update(des_rates['yaw'] - y_rate, dt)

        # Mix and Clip
        motor_velocities = (MIXING_MATRIX @ np.array([thrust, u_roll, u_pitch, u_yaw])) * MOTOR_DIRECTIONS
        for i, m in enumerate(motors):
            m.setVelocity(np.clip(motor_velocities[i], -576, 576))

        plotter.update({'roll': target_roll, 'pitch': target_pitch, 'yaw': target_yaw}, 
                        {'roll': roll, 'pitch': pitch, 'yaw': yaw})

except KeyboardInterrupt:
    print("\nInterrupted")

plotter.show_final()
