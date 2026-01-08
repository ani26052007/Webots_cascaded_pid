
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

    def reset(self):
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

# ---------------- LIVE PLOT ----------------
class RatePlot:
    def __init__(self, dt, window=5.0):
        self.dt = dt
        self.max_len = int(window / dt)
        self.t = deque(maxlen=self.max_len)
        self.ref = {'roll': deque(maxlen=self.max_len),
                    'pitch': deque(maxlen=self.max_len),
                    'yaw': deque(maxlen=self.max_len)}
        self.meas = {'roll': deque(maxlen=self.max_len),
                     'pitch': deque(maxlen=self.max_len),
                     'yaw': deque(maxlen=self.max_len)}
        self.ctrl = {'roll': deque(maxlen=self.max_len),
                     'pitch': deque(maxlen=self.max_len),
                     'yaw': deque(maxlen=self.max_len)}

        self.fig, self.ax = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
        self.lines = {}
        colors = ['r', 'g', 'b']
        for i, axis in enumerate(['roll','pitch','yaw']):
            self.lines[axis+'_ref'], = self.ax[i].plot([], [], colors[i]+'--', label='des_'+axis)
            self.lines[axis+'_meas'], = self.ax[i].plot([], [], colors[i]+'-', label='meas_'+axis)
            self.lines[axis+'_ctrl'], = self.ax[i].plot([], [], colors[i]+':', label='u_'+axis)
            self.ax[i].legend()
        plt.ion()
        plt.show()
        self.time = 0.0

    def update(self, ref_rates, meas_rates, ctrl):
        self.time += self.dt
        self.t.append(self.time)
        for axis in ['roll','pitch','yaw']:
            self.ref[axis].append(ref_rates[axis])
            self.meas[axis].append(meas_rates[axis])
            self.ctrl[axis].append(ctrl[axis])
            self.lines[axis+'_ref'].set_data(self.t, self.ref[axis])
            self.lines[axis+'_meas'].set_data(self.t, self.meas[axis])
            self.lines[axis+'_ctrl'].set_data(self.t, self.ctrl[axis])
        for a in self.ax:
            a.relim()
            a.autoscale_view()
        plt.pause(0.001)

# ---------------- WEBOTS SETUP ----------------
robot = Robot()
timestep = int(robot.getBasicTimeStep())
dt = timestep / 1000.0

# Motors
motor_names = ["front left propeller", "front right propeller",
               "rear left propeller", "rear right propeller"]
motors = [robot.getDevice(name) for name in motor_names]
for m in motors:
    m.setPosition(float('inf'))
    m.setVelocity(0.0)

# Sensors
gyro = robot.getDevice("gyro")
gyro.enable(timestep)

# ---------------- PID GAINS ----------------
# Start with much gentler gains for rate control
Kp_roll, Ki_roll, Kd_roll = -0.8, -0.20, -0.05
Kp_pitch, Ki_pitch, Kd_pitch = -0.8, -0.20, -0.05
Kp_yaw, Ki_yaw, Kd_yaw = -1.2,-0.1,-0.02

# Limit motor velocity adjustments (very conservative initially)
MAX_VEL_ADJUSTMENT = 10.0  # rad/s adjustment limit
OUTPUT_LIMIT = (-MAX_VEL_ADJUSTMENT, MAX_VEL_ADJUSTMENT)
INTEGRATOR_LIMIT = (-5.0, 5.0)

pid_roll  = PID(Kp_roll, Ki_roll, Kd_roll, OUTPUT_LIMIT, INTEGRATOR_LIMIT)
pid_pitch = PID(Kp_pitch, Ki_pitch, Kd_pitch, OUTPUT_LIMIT, INTEGRATOR_LIMIT)
pid_yaw   = PID(Kp_yaw, Ki_yaw, Kd_yaw, OUTPUT_LIMIT, INTEGRATOR_LIMIT)

# Hover velocity - use the reference value from the C++ code
T_hover = 68.5

# ---------------- MOTOR MIXER ----------------
def mixer(u_roll, u_pitch, u_yaw):
    FL = T_hover - u_roll + u_pitch - u_yaw
    FR = T_hover + u_roll + u_pitch + u_yaw
    RL = T_hover - u_roll - u_pitch + u_yaw
    RR = T_hover + u_roll - u_pitch - u_yaw
    return [FL, -FR, -RL, RR]  # match signs from PROTO

# ---------------- LIVE PLOT ----------------
plot = RatePlot(dt)

# ---------------- DESIRED RATES ----------------
ref_rates = {'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0}  # very small step to test stability
sim_time = 0.0
print("TAKE1")
# ---------------- MAIN LOOP ----------------
while robot.step(timestep) != -1:
    rates = gyro.getValues()  # [p, q, r]
    meas_rates = {'roll': rates[0], 'pitch': rates[1], 'yaw': rates[2]}
    
    sim_time += dt

    # Roll-rate command scheduling
    
    
    # Calculate errors and apply PID control
    error_roll = ref_rates['roll'] - meas_rates['roll']
    error_pitch = ref_rates['pitch'] - meas_rates['pitch']
    error_yaw = ref_rates['yaw'] - meas_rates['yaw']
    
    u_roll  = pid_roll.update(error_roll, dt)
    u_pitch = pid_pitch.update(error_pitch, dt)
    u_yaw   = pid_yaw.update(error_yaw, dt)
    ctrl = {'roll':u_roll, 'pitch':u_pitch, 'yaw':u_yaw}

    # Motor mixing
    motor_vels = mixer(u_roll, u_pitch, u_yaw)
    for m, vel in zip(motors, motor_vels):
        m.setVelocity(vel)
    
    rates = gyro.getValues()
    #print("gyro:", rates)
    #print("error_roll:", ref_rates['roll'] - rates[0])
    #print("u_roll:", u_roll)
    
    plot.update(ref_rates, meas_rates, ctrl)
    # Update plot
    if(sim_time/100 == 0):
        print("gyro:", rates)
        print("error_roll:", ref_rates['roll'] - rates[0])
        print("u_roll:", u_roll)
        