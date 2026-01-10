So as of now after lot of shitting around my rate loop has been done.
for the rate loop there were no crazy errors only difficulty was understanding the gains were -ve. this was a big ureka moment 
now i am working to build the attitude loop. few notable issues 
in the attitude loop the output was really noisy so i used a lowpass filter, also one more thing is 
there is a crazy amount of overshoot in the attitude loop , but there is also one more thing which i have observed is no matter what value of
kp_roll is there is this overshoot for all values around 32 deg by that i mean i have even tried for kp = 0 , no doubt the later results are 
diffrent that is the drone doesnt stabalizes, it crashes etc but this overshoot is almost everytime ther

1. Initial State Assessment

The initial flight tests showed significant instability across all axes, particularly during dynamic transitions.

    Failure Mode 1: Slow Pitch Recovery: The pitch axis exhibited extreme "sluggishness," taking over 30 seconds to return to zero after a disturbance.

    Failure Mode 2: Cross-Axis Coupling: A pitch command caused a massive drop in the roll angle (down to −50∘), indicating that the inner rate loops were not stiff enough to reject disturbances from neighboring motors.

    Failure Mode 3: Yaw Oscillation: The yaw axis suffered from chronic underdamping, resulting in persistent "ringing" that lasted nearly 60 seconds.

2. Debugging & Correction Strategies

The following improvements were implemented in the PID class and gain configurations to stabilize the craft:
A. Derivative-on-Measurement (DoM)

To eliminate "derivative kick"—a sharp spike in motor output caused by instantaneous changes in the target setpoint—the derivative term was modified to calculate the rate of change of the actual measurement rather than the error.

    Result: This allowed for smoother transitions during step inputs (like the 10° target change) without sacrificing damping performance.

B. Integral Anti-Windup & Filtering

    Anti-Windup: We implemented integrator_limits to prevent the integral term from accumulating to an unmanageable value when the drone was physically unable to reach a target (e.g., during takeoff or saturation).

    D-Term Filtering: A LowPassFilter was applied to the derivative calculation to prevent high-frequency sensor noise from being amplified and causing "jittery" motor behavior.

3. Axis-Specific Tuning Log

The following table summarizes the gain adjustments made to reach the final stable state:
Axis	Action Taken	Technical Justification
Roll	Increased Rate Kp​	Strengthened the inner loop to reject torque disturbances from other axes, reducing the −50∘ dip.
Pitch	Doubled Attitude Kp​	Provided the necessary "snap" to return the craft to level flight within 5 seconds instead of 30.
Yaw	Increased Kd​ & Output Limits	Used more aggressive damping to stop the 60s oscillation and increased authority to improve rise time.

https://youtu.be/ihEAPlJHq3w


made a velocity loop 
at first i thought there was coupling but there is no coupling 
https://youtu.be/F19_uiHjBGo
