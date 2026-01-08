So as of now after lot of shitting around my rate loop has been done.
for the rate loop there were no crazy errors only difficulty was understanding the gains were -ve. this was a big ureka moment 
now i am working to build the attitude loop. few notable issues 
in the attitude loop the output was really noisy so i used a lowpass filter, also one more thing is 
there is a crazy amount of overshoot in the attitude loop , but there is also one more thing which i have observed is no matter what value of
kp_roll is there is this overshoot for all values around 32 deg by that i mean i have even tried for kp = 0 , no doubt the later results are 
diffrent that is the drone doesnt stabalizes, it crashes etc but this overshoot is almost everytime ther
