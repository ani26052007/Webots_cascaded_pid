from controller import Robot
import numpy as np
from collections import deque
import matplotlib.pyplot as plt

# ---------------- PID CLASS ----------------
class PID:
    def __init__(self, kp, ki, kd, output_limits=None, integrator_limits=None):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limits = output_limits
        self.integrator_limits = integrator_limits
        self.integral = 0.0
        self.prev_error = 0.0

    def update(self, error, dt):
        p = self.kp * error
        self.integral += error * dt
        if self.integrator_limits:
            self.integral = np.clip(self.integral, self.integrator_limits[0], self.integrator_limits[1])
        i = self.ki * self.integral
        d = self.kd * (error - self.prev_error) / dt if dt > 0 else 0.0
        self.prev_error = error
        output = p + i + d
        if self.output_limits:
            output = np.clip(output, self.output_limits[0], self.output_limits[1])
        return output

# ---------------- ATTITUDE PLOTTING CLASS ----------------
# ---------------- NEW ATTITUDE MONITOR CLASS ----------------
class AttitudePlot:
    def __init__(self, dt, window=10.0):
        self.dt = dt
        self.max_len = int(window / dt)
        self.t_live = deque(maxlen=self.max_len)
        
        # History for Angles
        self.angles = {ax: {'target': deque(maxlen=self.max_len), 
                            'meas': deque(maxlen=self.max_len)} for ax in ['roll', 'pitch', 'yaw']}
        
        # Full History for the final report
        self.full_t = []
        self.full_data = {ax: {'target': [], 'meas': []} for ax in ['roll', 'pitch', 'yaw']}

        self.fig, self.ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        self.lines = {}
        colors = ['r', 'g', 'b']
        
        for i, axis in enumerate(['roll', 'pitch', 'yaw']):
            # Command/Target Angle (Dashed)
            self.lines[axis+'_target'], = self.ax[i].plot([], [], colors[i]+'--', label=f'Target {axis}°')
            # Actual Measured Angle (Solid)
            self.lines[axis+'_meas'], = self.ax[i].plot([], [], colors[i]+'-', linewidth=2, label=f'Actual {axis}°')
            
            self.ax[i].legend(loc='upper right')
            self.ax[i].set_ylabel('Degrees (°)')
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
            t_deg = np.degrees(target_rpy[axis])
            m_deg = np.degrees(meas_rpy[axis])
            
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
            axes[i].set_title(f"Final {axis.capitalize()} Angle Tracking")
            axes[i].set_ylabel("Degrees")
            axes[i].legend()
            axes[i].grid(True)
        plt.show()

# ---------------- WEBOTS SETUP ----------------
robot = Robot()
timestep = int(robot.getBasicTimeStep())
dt = timestep / 1000.0

motors = [robot.getDevice(name) for name in ["front left propeller", "front right propeller", "rear left propeller", "rear right propeller"]]
for m in motors:
    m.setPosition(float('inf'))
    m.setVelocity(0.0)

gps = robot.getDevice("gps"); imu = robot.getDevice("inertial unit"); gyro = robot.getDevice("gyro")
for s in [gps, imu, gyro]: s.enable(timestep)

# ---------------- CASCADED PID CONFIGURATION ----------------

# 1. INNER RATE LOOP (Your "Foundation")
# These stay exactly as they were since they are "perfected".
RATE_LIMITS, INT_LIMITS = (-100, 100), (-5, 5)
pid_roll_rate  = PID(-0.5, -0.05, -0.15, RATE_LIMITS, INT_LIMITS)
pid_pitch_rate = PID(-0.5, -0.05, -0.15, RATE_LIMITS, INT_LIMITS)
pid_yaw_rate   = PID(0.4, 0.02, 0.1, RATE_LIMITS, INT_LIMITS)

# 2. OUTER ATTITUDE LOOP (TUNE THESE NOW)
# If the drone wobbles/bounces back and forth, INCREASE KD_ATT or DECREASE KP_ATT.
# OUTER ATTITUDE LOOP - IMPROVED TUNING
KP_ATT = 1.5        # Reduced from 3.0 (less aggressive)
KD_ATT = 1.8        # Increased from 0.3 (more damping)

pid_att_roll  = PID(0.1, 0.1, KD_ATT, (-10, 10))  # Reduced I from 0.8
pid_att_pitch = PID(KP_ATT, 0.0, KD_ATT, (-10, 10))  # Keep I at 0
pid_att_yaw   = PID(1.5, 0.05, 0.1, (-5, 5))         # Keep as-is

# ---------------- CONSTANTS ----------------
TARGET_ALTITUDE = 1.0; K_VERTICAL_THRUST = 68.5
MIXING_MATRIX = np.array([[1, -1, 1, -1], [1, 1, 1, 1], [1, -1, -1, 1], [1, 1, -1, -1]])
MOTOR_DIRECTIONS = np.array([1, -1, -1, 1])

plotter = AttitudePlot(dt)
prev_z = 0.0
target_yaw = 0.0

# ---------------- MAIN LOOP ----------------
try:
    while robot.step(timestep) != -1:
        if robot.getTime() > 30.0: break
            
        # 1. READ SENSORS
        pos = gps.getValues()
        roll, pitch, yaw = imu.getRollPitchYaw()
        r_rate, p_rate, y_rate = gyro.getValues()

        # 2. ALTITUDE CONTROL
        v_z = (pos[2] - prev_z) / dt
        prev_z = pos[2]
        thrust = K_VERTICAL_THRUST + ((TARGET_ALTITUDE - pos[2]) * 20.0) - (v_z * 10.0)

        # 3. OUTER LOOP: ATTITUDE PID
        # Test: Tilt 10 degrees at T=2.0s
        target_roll = np.radians(0) if 2.0 < robot.getTime() < 10.0 else 0.0
        
        roll_err = target_roll - roll
        pitch_err = 0.0 - pitch
        yaw_err = target_yaw - yaw
        while yaw_err > np.pi: yaw_err -= 2 * np.pi
        while yaw_err < -np.pi: yaw_err += 2 * np.pi

        # These generate the TARGET RATES for the inner loop
        des_rates = {
            'roll':  pid_att_roll.update(roll_err, dt),
            'pitch': pid_att_pitch.update(pitch_err, dt),
            'yaw':   pid_att_yaw.update(yaw_err, dt)
        }

        # 4. INNER LOOP: RATE PID
        u_roll  = pid_roll_rate.update(des_rates['roll'] - r_rate, dt)
        u_pitch = pid_pitch_rate.update(des_rates['pitch'] - p_rate, dt)
        u_yaw   = pid_yaw_rate.update(des_rates['yaw'] - y_rate, dt)

        # 5. MIXER & OUTPUT
        control_vector = np.array([thrust, u_roll, u_pitch, u_yaw])
        motor_velocities = (MIXING_MATRIX @ control_vector) * MOTOR_DIRECTIONS
        for i, m in enumerate(motors):
            m.setVelocity(np.clip(motor_velocities[i], -576, 576))

        # 6. UPDATE PLOTS (Now tracking Angles)
        plotter.update({'roll': target_roll, 'pitch': 0.0, 'yaw': target_yaw}, 
                       {'roll': roll, 'pitch': pitch, 'yaw': yaw})

except KeyboardInterrupt: pass
plotter.show_final()