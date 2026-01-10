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

# ---------------- PLOTTING CLASS ----------------
class RatePlot:
    def __init__(self, dt, window=5.0):
        self.dt = dt
        self.max_len = int(window / dt)
        self.t_live = deque(maxlen=self.max_len)
        
        # Live display deques
        self.ref_live = {ax: deque(maxlen=self.max_len) for ax in ['roll', 'pitch', 'yaw']}
        self.meas_live = {ax: deque(maxlen=self.max_len) for ax in ['roll', 'pitch', 'yaw']}
        self.err_live = {ax: deque(maxlen=self.max_len) for ax in ['roll', 'pitch', 'yaw']}
        
        # FULL HISTORY storage for the final graph
        self.full_t = []
        self.full_ref = {ax: [] for ax in ['roll', 'pitch', 'yaw']}
        self.full_meas = {ax: [] for ax in ['roll', 'pitch', 'yaw']}
        self.full_err = {ax: [] for ax in ['roll', 'pitch', 'yaw']}

        self.fig, self.ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        self.lines = {}
        colors = ['r', 'g', 'b']
        for i, axis in enumerate(['roll','pitch','yaw']):
            self.lines[axis+'_ref'], = self.ax[i].plot([], [], colors[i]+'--', label='des_'+axis)
            self.lines[axis+'_meas'], = self.ax[i].plot([], [], colors[i]+'-', label='meas_'+axis)
            self.lines[axis+'_err'], = self.ax[i].plot([], [], color='violet', linestyle='-.', label='err_'+axis)
            
            self.ax[i].legend(loc='upper right', fontsize='small')
            self.ax[i].set_ylabel(f'{axis.capitalize()} Rate')
            self.ax[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.ion()
        plt.show()
        self.time = 0.0

    def update(self, ref_rates, meas_rates, ctrl):
        self.time += self.dt
        
        # Update Full History
        self.full_t.append(self.time)
        
        # Update Live Deques
        self.t_live.append(self.time)
        
        for axis in ['roll','pitch','yaw']:
            error = ref_rates[axis] - meas_rates[axis]
            
            # Save to Full History
            self.full_ref[axis].append(ref_rates[axis])
            self.full_meas[axis].append(meas_rates[axis])
            self.full_err[axis].append(error)
            
            # Update Live View
            self.ref_live[axis].append(ref_rates[axis])
            self.meas_live[axis].append(meas_rates[axis])
            self.err_live[axis].append(error)
            
            self.lines[axis+'_ref'].set_data(self.t_live, self.ref_live[axis])
            self.lines[axis+'_meas'].set_data(self.t_live, self.meas_live[axis])
            self.lines[axis+'_err'].set_data(self.t_live, self.err_live[axis])
            
        for a in self.ax:
            a.relim()
            a.autoscale_view()
        plt.pause(0.0001)

    def show_final(self):
        """Generates a static plot of the entire simulation history."""
        plt.ioff() # Turn off interactive mode
        plt.close(self.fig) # Close the live window
        
        final_fig, final_ax = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
        colors = ['r', 'g', 'b']
        
        for i, axis in enumerate(['roll','pitch','yaw']):
            final_ax[i].plot(self.full_t, self.full_ref[axis], color=colors[i], linestyle='--', label='Desired')
            final_ax[i].plot(self.full_t, self.full_meas[axis], color=colors[i], linestyle='-', label='Measured')
            final_ax[i].plot(self.full_t, self.full_err[axis], color='violet', linestyle='-.', label='Error')
            
            final_ax[i].set_title(f"Final {axis.capitalize()} History")
            final_ax[i].legend(loc='upper right')
            final_ax[i].grid(True)
        
        plt.xlabel("Time (s)")
        plt.tight_layout()
        print("Simulation ended. Showing final history graph...")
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

# ---------------- CONSTANTS ----------------
TARGET_ALTITUDE = 1.0; K_VERTICAL_THRUST = 68.5; KP_ATTITUDE = 5.0 
RATE_LIMITS, INT_LIMITS = (-100, 100), (-5, 5)

# Rate Loop: Goal is to eliminate the slow 'waves' and high-frequency 'jitter'
# Reduce Ki to stop the long-term oscillations (waves)
# Maintain a moderate Kd to act as a smooth brake
pid_roll  = PID(-0.5, -0.05, -0.15, RATE_LIMITS, INT_LIMITS)
pid_pitch = PID(-0.5, -0.05, -0.15, RATE_LIMITS, INT_LIMITS)

# Yaw: Needs much less Ki to stop the massive swinging seen in the bottom plot
pid_yaw   = PID(0.4, 0.02, 0.1, RATE_LIMITS, INT_LIMITS)

MIXING_MATRIX = np.array([[1, -1, 1, -1], [1, 1, 1, 1], [1, -1, -1, 1], [1, 1, -1, -1]])
MOTOR_DIRECTIONS = np.array([1, -1, -1, 1])

plotter = RatePlot(dt)
prev_z = 0.0

# ---------------- MAIN LOOP ----------------
# Set a duration for the simulation or break based on a condition
try:
    while robot.step(timestep) != -1:
        if robot.getTime() > 30.0: # Run for 10 seconds total
            break
            
        pos = gps.getValues()
        altitude = pos[2]
        roll, pitch, yaw = imu.getRollPitchYaw()
        r_rate, p_rate, y_rate = gyro.getValues()

        v_z = (altitude - prev_z) / dt
        prev_z = altitude
        thrust = K_VERTICAL_THRUST + ((TARGET_ALTITUDE - altitude) * 20.0) - (v_z * 10.0)

        target_roll = 0.1 if 2.0 < robot.getTime() < 5.0 else 0.0
        des_rates = {
            'roll':  (target_roll - roll) * KP_ATTITUDE,
            'pitch': (0.0 - pitch) * KP_ATTITUDE,
            'yaw':   0.0
        }

        u_roll  = pid_roll.update(des_rates['roll'] - r_rate, dt)
        u_pitch = pid_pitch.update(des_rates['pitch'] - p_rate, dt)
        u_yaw   = pid_yaw.update(des_rates['yaw'] - y_rate, dt)

        control_vector = np.array([thrust, u_roll, u_pitch, u_yaw])
        motor_velocities = (MIXING_MATRIX @ control_vector) * MOTOR_DIRECTIONS
        
        for i, m in enumerate(motors):
            m.setVelocity(np.clip(motor_velocities[i], -576, 576))

        plotter.update(des_rates, {'roll': r_rate, 'pitch': p_rate, 'yaw': y_rate}, {'roll': u_roll, 'pitch': u_pitch, 'yaw': u_yaw})

except KeyboardInterrupt:
    pass

# Show the final static history plot
plotter.show_final()