from controller import Robot
import numpy as np
from collections import deque
import matplotlib.pyplot as plt

# ---------------- LOW-PASS FILTER CLASS ----------------
class LowPassFilter:
    """Simple exponential moving average filter"""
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

# ---------------- IMPROVED PID CLASS ----------------
class PID:
    def __init__(self, kp, ki, kd, beta=None, output_limits=None, integrator_limits=None, 
                 derivative_on_measurement=False):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.beta = beta if beta else 0.3
        self.output_limits = output_limits
        self.integrator_limits = integrator_limits
        self.derivative_on_measurement = derivative_on_measurement
        
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_measurement = None
        
        # Derivative filter to reduce noise amplification
        self.d_filter = LowPassFilter(self.beta)

    def update(self, error, dt, measurement=None):
        # Proportional term
        p = self.kp * error
        
        # Integral term with anti-windup
        self.integral += error * dt
        if self.integrator_limits:
            self.integral = np.clip(self.integral, 
                                   self.integrator_limits[0], 
                                   self.integrator_limits[1])
        i = self.ki * self.integral
        
        # Derivative term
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
        
        # Compute output with saturation
        output = p + i + d
        if self.output_limits:
            output = np.clip(output, self.output_limits[0], self.output_limits[1])
        
        return output
    
    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_measurement = None
        self.d_filter.reset()

# ---------------- VELOCITY PLOTTING CLASS ----------------
class VelocityPlot:
    def __init__(self, dt, window=10.0):
        self.dt = dt
        self.max_len = int(window / dt)
        self.t_live = deque(maxlen=self.max_len)
        
        self.velocities = {ax: {'target': deque(maxlen=self.max_len), 
                               'meas': deque(maxlen=self.max_len)} 
                          for ax in ['vx', 'vy', 'vz']}
        
        self.full_t = []
        self.full_data = {ax: {'target': [], 'meas': []} 
                         for ax in ['vx', 'vy', 'vz']}

        self.fig, self.ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        self.lines = {}
        colors = ['r', 'g', 'b']
        labels = ['X (East)', 'Y (North)', 'Z (Up)']
        
        for i, (axis, label) in enumerate(zip(['vx', 'vy', 'vz'], labels)):
            self.lines[axis+'_target'], = self.ax[i].plot(
                [], [], colors[i]+'--', linewidth=2, label=f'Target {label}')
            self.lines[axis+'_meas'], = self.ax[i].plot(
                [], [], colors[i]+'-', linewidth=1.5, label=f'Actual {label}')
            
            self.ax[i].legend(loc='upper right')
            self.ax[i].set_ylabel('Velocity (m/s)')
            self.ax[i].grid(True, alpha=0.3)
        
        self.ax[0].set_title('X Velocity (East)')
        self.ax[1].set_title('Y Velocity (North)')
        self.ax[2].set_title('Z Velocity (Up)')
        self.ax[2].set_xlabel('Time (s)')
        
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
            axes[i].plot(self.full_t, self.full_data[axis]['target'], 
                        'k--', linewidth=2, label='Target')
            axes[i].plot(self.full_t, self.full_data[axis]['meas'], 
                        label='Measured', linewidth=1.5)
            axes[i].set_title(f"Final {label} Velocity Tracking")
            axes[i].set_ylabel("Velocity (m/s)")
            axes[i].set_xlabel("Time (s)")
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

# ---------------- WEBOTS SETUP ----------------
robot = Robot()
timestep = int(robot.getBasicTimeStep())
dt = timestep / 1000.0

motors = [robot.getDevice(name) for name in [
    "front left propeller", "front right propeller", 
    "rear left propeller", "rear right propeller"]]
for m in motors:
    m.setPosition(float('inf'))
    m.setVelocity(0.0)

gps = robot.getDevice("gps")
imu = robot.getDevice("inertial unit")
gyro = robot.getDevice("gyro")
for s in [gps, imu, gyro]:
    s.enable(timestep)

# ---------------- SENSOR FILTERS ----------------
roll_filter = LowPassFilter(alpha=0.3)
pitch_filter = LowPassFilter(alpha=0.3)
yaw_filter = LowPassFilter(alpha=0.3)

# ---------------- CASCADED PID CONFIGURATION ----------------

# 1. INNER RATE LOOP - Your working gains
RATE_LIMITS = (-100, 100)
INT_LIMITS = (-5, 5)
pid_roll_rate  = PID(-1.5, -0.05, -0.15, 0.3, RATE_LIMITS, INT_LIMITS)
pid_pitch_rate = PID(-1.5, -0.05, -0.15, 0.3, RATE_LIMITS, INT_LIMITS)
pid_yaw_rate   = PID(0.8, 0.02, 0.1, 0.3, RATE_LIMITS, INT_LIMITS)

# 2. ATTITUDE LOOP - Your tuned gains
pid_att_roll  = PID(
    kp=1.5, ki=0.3, kd=0.6, beta=0.5,
    output_limits=(-0.8, 0.8),
    integrator_limits=(-0.2, 0.2),
    derivative_on_measurement=False
)

pid_att_pitch = PID(
    kp=5, ki=0.1, kd=0.2, beta=0.7,
    output_limits=(-0.8, 0.8),
    integrator_limits=(-0.2, 0.2),
    derivative_on_measurement=True
)

pid_att_yaw = PID(
    kp=3, ki=0.05, kd=1.2, beta=0.6,
    output_limits=(-0.5, 0.5),
    integrator_limits=(-0.1, 0.1),
    derivative_on_measurement=True
)

# 3. VELOCITY LOOP - CONSERVATIVE STARTING GAINS
# Start with ONLY vertical velocity, tune X and Y after
pid_vel_x = PID(
    kp=8.5,              # Increased from 7.0 (X is stable, can push harder)
    ki=0.45,             # Slightly increased for better steady-state
    kd=2.8,              # Increased for better damping at higher Kp
    beta=0.35,           # Less filtering for faster response
    output_limits=(-0.5, 0.5),  # ~29° max tilt
    integrator_limits=(-0.06, 0.06),  # Tighter to prevent windup
    derivative_on_measurement=True
)

pid_vel_y = PID(
    kp=8.5,              # More conservative than X (Y still has issues)
    ki=0.35,             
    kd=2.5,              # Much higher damping for Y-axis
    beta=0.35,
    output_limits=(-0.5, 0.5),
    integrator_limits=(-0.06, 0.06),
    derivative_on_measurement=True
)

pid_vel_z = PID(
    kp=20.0,             # Keep - working well
    ki=3.0,              # Keep - working well
    kd=10.0,             # Keep - working well
    beta=0.5,
    output_limits=(-30, 30),
    integrator_limits=(-5, 5),
    derivative_on_measurement=True
)

# ---------------- CONSTANTS ----------------
TARGET_ALTITUDE = 1.0
K_VERTICAL_THRUST = 68.5
DRONE_MASS = 1.3  # kg, adjust to your drone
g = 9.81

MIXING_MATRIX = np.array([
    [1, -1,  1, -1], 
    [1,  1,  1,  1], 
    [1, -1, -1,  1], 
    [1,  1, -1, -1]
])
MOTOR_DIRECTIONS = np.array([1, -1, -1, 1])

plotter = VelocityPlot(dt)

# Velocity storage
velocity = {'x': 0.0, 'y': 0.0, 'z': 0.0}

# ---------------- MAIN LOOP ----------------
print("Starting velocity control simulation...")
print("Phase 1: Hover and tune Z velocity")
print("Phase 2: Test X/Y velocity after Z is stable")
print("=" * 60)

try:
    while robot.step(timestep) != -1:
        if robot.getTime() > 50.0:
            break
            
        # 1. READ AND FILTER SENSORS
        pos = gps.getValues()
        roll_raw, pitch_raw, yaw_raw = imu.getRollPitchYaw()
        r_rate, p_rate, y_rate = gyro.getValues()
        
        roll = roll_filter.update(roll_raw)
        pitch = pitch_filter.update(pitch_raw)
        yaw = yaw_filter.update(yaw_raw)

        # 2. GET VELOCITIES (directly from GPS - much better than differentiation!)
        gps_speed_vector = gps.getSpeedVector()
        velocity['x'] = gps_speed_vector[0]  # East
        velocity['y'] = gps_speed_vector[1]  # North
        velocity['z'] = gps_speed_vector[2]  # Up

        # 3. VELOCITY TARGETS (Test sequence)
        time = robot.getTime()
        
        # PHASE 1: Pure Z-axis (0-10s) - Verify altitude hold works
        if time < 10.0:
            target_vx, target_vy, target_vz = 0.0, 0.0, 0.0
            phase = "HOVER"
        
        # PHASE 2: X-axis only (10-20s) - Tune X independently
        elif 10.0 <= time < 15.0:
            target_vx, target_vy, target_vz = 1.0, 0.0, 0.0
            phase = "X_STEP"
        elif 15.0 <= time < 20.0:
            target_vx, target_vy, target_vz = 0.0, 0.0, 0.0
            phase = "X_RETURN"
        
        # PHASE 3: Y-axis only (20-30s) - Tune Y independently
        elif 20.0 <= time < 25.0:
            target_vx, target_vy, target_vz = 0.0, 1.0, 0.0
            phase = "Y_STEP"
        elif 25.0 <= time < 30.0:
            target_vx, target_vy, target_vz = 0.0, 0.0, 0.0
            phase = "Y_RETURN"
        
        # PHASE 4: Combined XY (30-40s) - Test coupling
        elif 30.0 <= time < 35.0:
            target_vx, target_vy, target_vz = 0.7, 0.7, 0.0
            phase = "XY_DIAGONAL"
        elif 35.0 <= time < 40.0:
            target_vx, target_vy, target_vz = 0.0, 0.0, 0.0
            phase = "XY_RETURN"
        
        # PHASE 5: Z movement (40-50s) - Test altitude changes
        elif 40.0 <= time < 45.0:
            target_vx, target_vy, target_vz = 0.0, 0.0, 0.5
            phase = "Z_CLIMB"
        elif 45.0 <= time < 50.0:
            target_vx, target_vy, target_vz = 0.0, 0.0, -0.3
            phase = "Z_DESCEND"
        else:
            target_vx, target_vy, target_vz = 0.0, 0.0, 0.0
            phase = "FINAL_HOVER"
        

        # 4. VELOCITY LOOP (OUTER MOST LOOP)
        # Calculate velocity errors in world frame
        e_vx_world = target_vx - velocity['x']
        e_vy_world = target_vy - velocity['y']
        e_vz = target_vz - velocity['z']
        
        # Convert horizontal velocity errors to body frame (only need yaw!)
        cy = np.cos(yaw)
        sy = np.sin(yaw)
        
        e_vx_body = cy * e_vx_world + sy * e_vy_world
        e_vy_body = -sy * e_vx_world + cy * e_vy_world
        
        # Run velocity PIDs (output = desired accelerations)
        ax_body = pid_vel_x.update(e_vx_body, dt, measurement=velocity['x'])
        ay_body = pid_vel_y.update(e_vy_body, dt, measurement=velocity['y'])
        az = pid_vel_z.update(e_vz, dt, measurement=velocity['z'])
        
        # Altitude: adjust base thrust
        thrust = K_VERTICAL_THRUST + DRONE_MASS * az
        
        # Convert desired accelerations to desired angles
        # For small angles: tan(θ) ≈ θ ≈ a/g
        target_pitch = np.arctan2(ax_body, g) 
        target_roll = np.arctan2(-ay_body, g)
        
        
        # For now, keep yaw at 0 (tune yaw velocity later if needed)
        target_yaw = 0.0

        # 5. ATTITUDE LOOP
        roll_err = target_roll - roll
        pitch_err = target_pitch - pitch
        yaw_err = target_yaw - yaw
        
        # Yaw wraparound
        while yaw_err > np.pi:
            yaw_err -= 2 * np.pi
        while yaw_err < -np.pi:
            yaw_err += 2 * np.pi

        des_rates = {
            'roll':  pid_att_roll.update(roll_err, dt, measurement=roll),
            'pitch': pid_att_pitch.update(pitch_err, dt, measurement=pitch),
            'yaw':   pid_att_yaw.update(yaw_err, dt)
        }

        # 6. RATE LOOP (INNER MOST LOOP)
        u_roll  = pid_roll_rate.update(des_rates['roll'] - r_rate, dt)
        u_pitch = pid_pitch_rate.update(des_rates['pitch'] - p_rate, dt)
        u_yaw   = pid_yaw_rate.update(des_rates['yaw'] - y_rate, dt)

        # 7. MIXER & OUTPUT
        control_vector = np.array([thrust, u_roll, u_pitch, u_yaw])
        motor_velocities = (MIXING_MATRIX @ control_vector) * MOTOR_DIRECTIONS
        
        for i, m in enumerate(motors):
            m.setVelocity(np.clip(motor_velocities[i], -576, 576))

        # 8. UPDATE PLOTS
        plotter.update(
            {'vx': target_vx, 'vy': target_vy, 'vz': target_vz}, 
            {'vx': velocity['x'], 'vy': velocity['y'], 'vz': velocity['z']}
        )
        
        # Enhanced diagnostics
        if abs(time % 1.0) < dt:  # Print every 1 second
            print(f"[{phase:12s}] t={time:4.1f}s | "
                  f"Vx: {velocity['x']:6.3f} → {target_vx:5.2f} (err: {target_vx - velocity['x']:+6.3f}) | "
                  f"Vy: {velocity['y']:6.3f} → {target_vy:5.2f} (err: {target_vy - velocity['y']:+6.3f}) | "
                  f"Vz: {velocity['z']:6.3f} → {target_vz:5.2f} (err: {target_vz - velocity['z']:+6.3f}) | "
                  f"Alt: {pos[2]:.2f}m | "
                  f"R:{np.degrees(roll):+5.1f}° P:{np.degrees(pitch):+5.1f}°")
        
except KeyboardInterrupt:
    print("\nSimulation interrupted by user")

print("\nShowing final velocity results...")
plotter.show_final()