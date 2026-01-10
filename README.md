# Cascaded Quadcopter PID Controller (Webots)

A high-performance, 4-layer cascaded PID control system for a quadrotor implemented in the Webots simulator. This project demonstrates a complete control engineering workflow, from raw motor rate stabilization to fully autonomous GPS-based trajectory tracking.

## 🚀 Overview

This controller manages the complex dynamics of drone flight by nesting four distinct PID loops. It includes advanced features like **Derivative-on-Measurement (DoM)** to prevent setpoint kicks, **Integral Anti-Windup** for saturation management, and **Low-Pass Filtering** to handle sensor noise.

## Control Architecture

The system translates high-level coordinates into motor voltages through the following hierarchy:

1. **Position Loop**: Compares GPS data to target (X,Y,Z) and outputs World-Frame Velocity.
2. **Velocity Loop**: Translates world velocity to Body-Frame (via Yaw rotation) and outputs target tilt angles (Pitch/Roll).
3. **Attitude Loop**: Converts target angles into desired Angular Rates (rad/s).
4. **Rate Loop**: The fastest inner loop; translates angular rates into specific Motor Velocities.

## 📂 Folder Structure

The repository tracks the incremental development of the control stack:
```
.
├── controllers
|   ├──  basic_altitude_og_insp        # understood how the pre build controller works
│   ├── raw_rate_working         # Milestone 1: Inner-most rate loop (Restorative torque)
│   ├── attitude_and_rate        # Milestone 2: Leveling & orientation stabilization
│   ├── velocity_attitude_rate   # Milestone 3: Horizontal velocity & drift control
│   └── pos_vel_att_rate         # Milestone 4: FULL AUTONOMY (3D Waypoint Navigation)
├── worlds
│   └── my_world.wbt             # Webots simulation environment
└── README.md
```

## 🛠 Build & Run Instructions

### 1. Prerequisites

- **Webots Simulator**: [Download here](https://cyberbotics.com/)
- **Python 3.x**
- **Dependencies**:
```bash
  pip install numpy matplotlib
```

### 2. Running the Final Controller

1. Clone this repository or navigate to the `cascade_pid` folder.
2. Open Webots and load `worlds/my_world.wbt`.
3. In the Webots Scene Tree, select your Drone/Robot node.
4. In the controller field, click **Select...** and choose `pos_vel_att_rate`.
5. Press **Play** (top toolbar).
6. A real-time Matplotlib window will launch, displaying the live tracking of X,Y,Z targets vs. actual measurements.

## 📈 Development Log & Tuning Journey

### Phase 1: The Rate Loop (The "Eureka" Moment)

- **Challenge**: The drone would instantly flip and crash during early tests.
- **Solution**: Realized that for this specific motor mixing matrix and propeller orientation, the gains must be **negative**. This was a critical turning point in achieving restorative torque.

### Phase 2: The Attitude Loop (Overshoot & Noise)

- **Issue**: Encountered a persistent 32° overshoot and jittery motor behavior.
- **Correction**: 
  - Implemented **Derivative-on-Measurement (DoM)**: Calculates the D-term based on the change in sensors rather than error, eliminating "spikes" during setpoint changes.
  - **Filtering**: Applied a `LowPassFilter` (α=0.3) to raw IMU and Gyro data to clean the signal before it enters the PID logic.

### Phase 3: Velocity & Position Loops

- **Velocity**: Implemented the rotation matrix to transform World-Frame errors into Body-Frame commands.
- **Position**: Built a state-machine trajectory that commands the drone to follow a square: `(0,0)→(2,0)→(2,2)→(0,2)→(0,0)` at a constant 1.0m altitude.
- **Observation**: Noted slight coupling during rapid Z-axis climbs, which is successfully dampened by the outer position loops.

## 🎥 Progress Gallery

| Milestone | Technical Focus | Video Link |
|-----------|----------------|------------|
| Stability | Rate & Attitude loops (Leveling) | [Watch on YouTube](https://youtu.be/ihEAPlJHq3w) |
| Translation | Velocity loop (Body-frame transform) | [Watch on YouTube](https://youtu.be/F19_uiHjBGo) |
| Full Autonomy | Position loop (Square Trajectory) | [Watch on YouTube](https://youtu.be/7FwQOgcbXuc) |

## ⚙️ Key Technical Features

- **Anti-Windup**: `integrator_limits` prevent the integral term from accumulating when the motors are at max capacity.
- **DoM Logic**: Prevents "derivative kick" for smoother flight during aggressive maneuvers.
- **Live Telemetry**: Uses `matplotlib` with `collections.deque` for high-efficiency real-time data visualization.

## ⚠️ Known Limitations & Future Work

While the controller is fully autonomous, the following areas are identified for further tuning:
- **Attitude Overshoot**: There is currently a 30-40° overshoot in the attitude loop during aggressive steps.
- **Z-Axis Coupling**: Rapid changes in altitude (Z-velocity) currently induce minor coupling errors in the X and Y velocities. Current workaround: The outer Position Loop successfully dampens these errors over time.


