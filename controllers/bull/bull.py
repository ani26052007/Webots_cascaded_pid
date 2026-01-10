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
    def __init__(self, kp, ki, kd,beta = None, output_limits=None, integrator_limits=None, 
                 derivative_on_measurement=False):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.beta = beta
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
        
        # Derivative term - CRITICAL IMPROVEMENT
        if self.derivative_on_measurement and measurement is not None:
            # Use derivative of MEASUREMENT (not error) to avoid derivative kick
            if self.prev_measurement is not None and dt > 0:
                d_raw = -self.kd * (measurement - self.prev_measurement) / dt
                d = self.d_filter.update(d_raw)  # Filter to reduce noise
            else:
                d = 0.0
            self.prev_measurement = measurement
        else:
            # Traditional derivative on error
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

# ---------------- ATTITUDE PLOTTING CLASS ----------------
class AttitudePlot:
    def __init__(self, dt, window=10.0):
        self.dt = dt
        self.max_len = int(window / dt)
        self.t_live = deque(maxlen=self.max_len)
        
        self.angles = {ax: {'target': deque(maxlen=self.max_len), 
                            'meas': deque(maxlen=self.max_len)} 
                      for ax in ['roll', 'pitch', 'yaw']}
        
        self.full_t = []
        self.full_data = {ax: {'target': [], 'meas': []} 
                         for ax in ['roll', 'pitch', 'yaw']}

        self.fig, self.ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        self.lines = {}
        colors = ['r', 'g', 'b']
        
        for i, axis in enumerate(['roll', 'pitch', 'yaw']):
            self.lines[axis+'_target'], = self.ax[i].plot(
                [], [], colors[i]+'--', linewidth=2, label=f'Target {axis}°')
            self.lines[axis+'_meas'], = self.ax[i].plot(
                [], [], colors[i]+'-', linewidth=1.5, label=f'Actual {axis}°')
            
            self.ax[i].legend(loc='upper right')
            self.ax[i].set_ylabel('Degrees (°)')
            self.ax[i].grid(True, alpha=0.3)
        
        self.ax[0].set_title('Roll Angle Tracking')
        self.ax[1].set_title('Pitch Angle Tracking')
        self.ax[2].set_title('Yaw Angle Tracking')
        self.ax[2].set_xlabel('Time (s)')
        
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
            axes[i].plot(self.full_t, self.full_data[axis]['target'], 
                        'k--', linewidth=2, label='Target')
            axes[i].plot(self.full_t, self.full_data[axis]['meas'], 
                        label='Measured', linewidth=1.5)
            axes[i].set_title(f"Final {axis.capitalize()} Angle Tracking")
            axes[i].set_ylabel("Degrees")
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

# 1. INNER RATE LOOP - Keep your working gains
RATE_LIMITS = (-100, 100)
INT_LIMITS = (-5, 5)
pid_roll_rate  = PID(-1.5, -0.05, -0.15,0.3, RATE_LIMITS, INT_LIMITS)
pid_pitch_rate = PID(-1.5, -0.05, -0.15,0.3, RATE_LIMITS, INT_LIMITS)
pid_yaw_rate   = PID(0.8, 0.02, 0.1,0.3, RATE_LIMITS, INT_LIMITS)

# 2. ATTITUDE LOOP 
# CONSERVATIVE STARTING POINT:
pid_att_roll  = PID(
    kp=1.5,              # Increased for faster response
    ki=0.3,              # Small integral to eliminate steady-state error
    kd=0.6,              # Increased damping to prevent overshoot
    beta = 0.5,
    output_limits=(-0.8, 0.8),  # Slightly higher rate commands
    integrator_limits=(-0.2, 0.2),  # Prevent integral windup
    derivative_on_measurement=False
)

pid_att_pitch = PID(
    kp=5,          # more restoring torque
    ki=0.1,
    kd=0.2,          # less damping
    beta = 0.7,
    output_limits=(-0.8, 0.8),
    integrator_limits=(-0.2, 0.2),
    derivative_on_measurement=True
)

pid_att_yaw = PID(
    kp=3,              # Increased for better yaw tracking
    ki=0.05,              # Small integral for yaw drift
    kd=1.2,             # More damping for yaw
    beta = 0.6,
    output_limits=(-0.5, 0.5),
    integrator_limits=(-0.1, 0.1),
    derivative_on_measurement=True
)

# ---------------- CONSTANTS ----------------
TARGET_ALTITUDE = 1.0
K_VERTICAL_THRUST = 68.5
MIXING_MATRIX = np.array([
    [1, -1,  1, -1], 
    [1,  1,  1,  1], 
    [1, -1, -1,  1], 
    [1,  1, -1, -1]
])
MOTOR_DIRECTIONS = np.array([1, -1, -1, 1])

plotter = AttitudePlot(dt)
prev_z = 0.0


# ---------------- MAIN LOOP ----------------
print("Starting flight simulation with improved PID...")
print("Using derivative-on-measurement to prevent derivative kick")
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

        # 2. ALTITUDE CONTROL
        v_z = (pos[2] - prev_z) / dt
        prev_z = pos[2]
        thrust = K_VERTICAL_THRUST + ((TARGET_ALTITUDE - pos[2]) * 20.0) - (v_z * 10.0)

        # 3. OUTER LOOP: ATTITUDE PID
        target_roll = np.radians(10.0) if 10.0 < robot.getTime() < 15.0 else 0.0
        target_pitch = np.radians(10.0) if 10.0 < robot.getTime() < 15.0 else 0.0
        target_yaw = np.radians(10.0) if 10.0 < robot.getTime() < 15.0 else 0.0
        
        roll_err = target_roll - roll
        pitch_err = target_pitch - pitch
        yaw_err = target_yaw - yaw
        
        # Yaw wraparound
        while yaw_err > np.pi:
            yaw_err -= 2 * np.pi
        while yaw_err < -np.pi:
            yaw_err += 2 * np.pi

        # IMPORTANT: Pass measurement to PID for derivative-on-measurement
        des_rates = {
            'roll':  pid_att_roll.update(roll_err, dt, measurement=roll),
            'pitch': pid_att_pitch.update(pitch_err, dt, measurement=pitch),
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

        # 6. UPDATE PLOTS
        plotter.update(
            {'roll': target_roll, 'pitch': target_pitch, 'yaw': target_yaw}, 
            {'roll': roll, 'pitch': pitch, 'yaw': yaw}
        )
        
        # Print diagnostics
        if abs(robot.getTime() % 2.0) < dt:
            print(f"t={robot.getTime():.1f}s | "
                  f"Roll: {np.degrees(roll):6.2f}° (tgt: {np.degrees(target_roll):5.2f}°, err: {np.degrees(roll_err):6.2f}°) | "
                  f"Pitch: {np.degrees(pitch):6.2f}° | "
                  f"Alt: {pos[2]:.2f}m")

except KeyboardInterrupt:
    print("\nSimulation interrupted by user")

print("\nShowing final results...")
plotter.show_final()