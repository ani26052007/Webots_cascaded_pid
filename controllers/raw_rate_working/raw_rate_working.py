from controller import Robot
import numpy as np
from collections import deque
import matplotlib.pyplot as plt

class PID:
    def __init__(self, kp, ki, kd, output_limits=None, integrator_limits=None):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.output_limits = output_limits
        self.integrator_limits = integrator_limits
        self.integral = 0.0
        self.prev_error = 0.0

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0

    def update(self, error, dt):
        p = self.kp * error
        
        # Integrator with anti-windup clamping to prevent overshoot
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

class RatePlot:
    def __init__(self, dt, window=5.0):
        self.dt = dt
        self.max_len = int(window / dt)
        self.t = deque(maxlen=self.max_len)
        self.ref = {ax: deque(maxlen=self.max_len) for ax in ['roll', 'pitch', 'yaw']}
        self.meas = {ax: deque(maxlen=self.max_len) for ax in ['roll', 'pitch', 'yaw']}
        self.ctrl = {ax: deque(maxlen=self.max_len) for ax in ['roll', 'pitch', 'yaw']}

        self.fig, self.ax = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
        self.lines = {}
        colors = ['r', 'g', 'b']
        
        for i, axis in enumerate(['roll', 'pitch', 'yaw']):
            self.lines[axis+'_ref'], = self.ax[i].plot([], [], colors[i]+'--', label=f'Target {axis}')
            self.lines[axis+'_meas'], = self.ax[i].plot([], [], colors[i]+'-', label=f'Actual {axis}')
            self.lines[axis+'_ctrl'], = self.ax[i].plot([], [], colors[i]+':', label=f'Correction')
            self.ax[i].legend(loc='upper right')
            
        plt.ion()
        plt.show()
        self.time = 0.0

    def update(self, ref_rates, meas_rates, ctrl):
        self.time += self.dt
        self.t.append(self.time)
        for axis in ['roll', 'pitch', 'yaw']:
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

robot = Robot()
timestep = int(robot.getBasicTimeStep())
dt = timestep / 1000.0

motor_names = ["front left propeller", "front right propeller", "rear left propeller", "rear right propeller"]
motors = [robot.getDevice(name) for name in motor_names]
for m in motors:
    m.setPosition(float('inf'))
    m.setVelocity(0.0)

gyro = robot.getDevice("gyro")
gyro.enable(timestep)

# Rate controllers: These fight against rotation to keep the drone from tumbling
pid_roll  = PID(-0.8, -0.20, -0.05, (-10.0, 10.0), (-5.0, 5.0))
pid_pitch = PID(-0.8, -0.20, -0.05, (-10.0, 10.0), (-5.0, 5.0))
pid_yaw   = PID(-1.2, -0.1, -0.02, (-10.0, 10.0), (-5.0, 5.0))

T_hover = 68.5 

def mixer(u_roll, u_pitch, u_yaw):
    # Maps abstract Roll/Pitch/Yaw commands to the specific 4-motor geometry (X-configuration)
    FL = T_hover - u_roll + u_pitch - u_yaw
    FR = T_hover + u_roll + u_pitch + u_yaw
    RL = T_hover - u_roll - u_pitch + u_yaw
    RR = T_hover + u_roll - u_pitch - u_yaw
    # Negative signs account for clockwise vs counter-clockwise motor rotation
    return [FL, -FR, -RL, RR]

plot = RatePlot(dt)
ref_rates = {'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0}
sim_time = 0.0

while robot.step(timestep) != -1:
    rates = gyro.getValues()
    meas_rates = {'roll': rates[0], 'pitch': rates[1], 'yaw': rates[2]}
    sim_time += dt

    # Error calculation: (Desired Rate - Actual Rate)
    u_roll  = pid_roll.update(ref_rates['roll'] - meas_rates['roll'], dt)
    u_pitch = pid_pitch.update(ref_rates['pitch'] - meas_rates['pitch'], dt)
    u_yaw   = pid_yaw.update(ref_rates['yaw'] - meas_rates['yaw'], dt)
    
    ctrl = {'roll': u_roll, 'pitch': u_pitch, 'yaw': u_yaw}
    motor_vels = mixer(u_roll, u_pitch, u_yaw)
    
    for m, vel in zip(motors, motor_vels):
        m.setVelocity(vel)
    
    plot.update(ref_rates, meas_rates, ctrl)
