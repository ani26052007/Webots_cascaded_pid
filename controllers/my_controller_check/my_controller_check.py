from controller import Robot

robot = Robot()

timestep = int(robot.getBasicTimeStep())

for i in range(robot.getNumberOfDevices()):
    d = robot.getDeviceByIndex(i)
    print(d.getName(), d.getNodeType())

while robot.step(timestep) != -1:

    pass

