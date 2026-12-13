import RoboKDC as ro
import numpy as np
from dataclasses import dataclass, field

# Define PID Controller Dataclass

class Controller:
    Kp_pos: float # P term gain
    Ki_pos: float # I term gain
    Kd_pos: float # D term gain
    Kp_vel: float # P term gain
    Ki_vel: float # I term gain
    Kd_vel: float # D term gain
    i_pos: float # Previous I term
    i_vel: float 
    target_pos: float # Position setpoint
    target_vel: float # Velocity setpoint
    error_pos: float # Position Error
    last_error_pos: float
    error_vel: float # Velocity Error
    last_error_vel: float
    update_period: float # Update Period (s)
    running_mode: int # 0 = position, 1 = velocity, 2 = cascade
    output: float # output duty cycle
    max_vel: float # maximum angular velocity (pi rad/s = 100)

    def __init__(self, update_period, max_vel=0.05):
        self.update_period = update_period
        self.running_mode = 2  # 0: pos only, 1: vel only, 2: cascaded pos -> vel

        # Position PID (outer loop -> outputs target_vel)
        self.Kp_pos, self.Ki_pos, self.Kd_pos = 15.0, 0.03, 10.0
        self.target_pos = 0.0
        self.error_pos = 0.0
        self.last_error_pos = 0.0
        self.i_pos = 0.0
        self.max_vel = max_vel

        # Velocity PID (inner loop -> outputs duty cycle)
        self.Kp_vel, self.Ki_vel, self.Kd_vel = 500.0, 0.0, 0.0
        self.target_vel = 0.0
        self.error_vel = 0.0
        self.last_error_vel = 0.0
        self.i_vel = 0.0

        self.output = 0.0

    def _clamp(self, val, low, high):
        return np.float64(np.maximum(low,np.minimum(high,val)))

    def _step_pid(self, error, last_error, i_term, kp, ki, kd, i_limit, out_low, out_high):
        p = kp * error
        i_term = self._clamp(i_term + ki * error * self.update_period, -i_limit, i_limit)
        d = kd * ((error - last_error) / self.update_period)
        out = self._clamp(p + i_term + d, out_low, out_high)
        return out, i_term, error

    def loopPID(self, current_val, current_vel=None):
        if self.running_mode == 0:
            # Standalone position mode
            self.error_pos = self.target_pos - current_val
            self.output, self.i_pos, self.last_error_pos = self._step_pid(
                self.error_pos, self.last_error_pos, self.i_pos,
                self.Kp_pos, self.Ki_pos, self.Kd_pos,
                i_limit=25.0, out_low=-100.0, out_high=100.0
            )

        elif self.running_mode == 1:
            # Standalone velocity mode -> duty cycle
            self.error_vel = self.target_vel - current_val
            self.output, self.i_vel, self.last_error_vel = self._step_pid(
                self.error_vel, self.last_error_vel, self.i_vel,
                self.Kp_vel, self.Ki_vel, self.Kd_vel,
                i_limit=25.0, out_low=-100.0, out_high=100.0
            )

        elif self.running_mode == 2:
            # Cascaded mode: current_val is current_pos; current_vel is measured velocity
            vel_feedback = current_val if current_vel is None else current_vel

            # 1. Outer loop adjusts self.target_vel
            self.error_pos = self.target_pos - current_val
            self.target_vel, self.i_pos, self.last_error_pos = self._step_pid(
                self.error_pos, self.last_error_pos, self.i_pos,
                self.Kp_pos, self.Ki_pos, self.Kd_pos,
                i_limit=self.max_vel, out_low=-self.max_vel, out_high=self.max_vel
            )

            # 2. Inner loop runs velocity PID and sets duty cycle only
            self.error_vel = self.target_vel - vel_feedback
            self.output, self.i_vel, self.last_error_vel = self._step_pid(
                self.error_vel, self.last_error_vel, self.i_vel,
                self.Kp_vel, self.Ki_vel, self.Kd_vel,
                i_limit=25.0, out_low=-100.0, out_high=100.0
            )

        return self.output

@dataclass
class Physics:
    Ix: float # Moment of inertia on x-axis
    Iy: float # Moment of inertia on x-axis
    Iz: float # Moment of inertia on x-axis
    wx: float # Angular velocity on x-axis
    wy: float # Angular velocity on x-axis
    wz: float # Angular velocity on x-axis
    Hvect: np.ndarray # Angular Momentum vector
    mass: float # Mass of object

class User:
    name: str # user name
    a: float # semi major axis user input
    e: float # eccentricity user input
    i: float # inclination user input
    om: float # RAAN user input
    w: float # AoP user input
    nu: float # True Anomaly user input
    mode: int # 0 = no rotation/fixed angle, 1 = fixed rotation rate, 2 = nadir, 3 = antinadir, 4 = prograde, 5 = retrograde
    roll: float # Mode 0 fixed angles
    pitch: float
    yaw: float
    rollrate: float # Mode 1 fixed rotation rates
    pitchrate: float
    yawrate: float
    lastInput: float
    oe: np.ndarray = np.zeros([1,6]) # Orbit Elements Vector

    def __init__(self, name, mode, a, e = 0, i = 0, om = 0, w = 0, nu = 0):
        # Set Initial Parameters
        self.name = name
        self.mode = mode
        self.a = a
        self.e = e
        self.i = i
        self.om = om
        self.w = w
        self.nu = nu
        self.roll = 0
        self.pitch = 0
        self.yaw = 0
        self.rollrate = 0.001
        self.pitchrate = 0.001
        self.yawrate = 0.001
        self.lastInput = 0

    def UpdateOE(self):
        # Ensure the OE vector has all of the most recent Keplerian Parameters
        self.oe = np.array([self.a,self.e,self.i,self.om,self.w,self.nu])

    def UpdateInputs(self,mode,angles: np.ndarray,rates: np.ndarray,currTime: float):
        # Update call for user inputs for mode, angle, and rate
        self.mode = mode
        self.roll = angles[0]
        self.pitch = angles[1]
        self.yaw = angles[2]
        self.rollrate = rates[0]
        self.pitchrate = rates[1]
        self.yawrate = rates[2]
        self.lastInput = currTime

class Satellite:
    rx: np.ndarray # Cartesian Pos x
    ry: np.ndarray # Cartesian Pos y
    rz: np.ndarray # Cartesian Pos z
    vx: np.ndarray # Cartesian Vel x
    vy: np.ndarray # Cartesian Vel y
    vz: np.ndarray # Cartesian Vel z
    x_des: np.ndarray # Pointing direction vector x_hat desired
    y_des: np.ndarray # Pointing direction vector y_hat desired
    z_des: np.ndarray # Pointing direction vector z_hat desired
    x_curr: np.ndarray # Pointing direction vector x_hat current
    y_curr: np.ndarray # Pointing direction vector y_hat current
    z_curr: np.ndarray # Pointing direction vector z_hat current
    orient: np.ndarray # [roll,pitch,yaw] (rad)
    sat_phys: Physics # physics data of the whole satellite
    wheel_x: Physics # physics data of the x-axis reaction wheel
    wheel_y: Physics # physics data of the y-axis reaction wheel
    wheel_z: Physics # physics data of the z-axis reaction wheel
    xPID: Controller # PID Controller for x-axis
    yPID: Controller # PID Controller for y-axis
    zPID: Controller # PID Controller for z-axis

    def __init__(self, rx, ry, rz):
        self.rx = rx
        self.ry = ry
        self.rz = rz

        # Set default values for everything, define only with position
        n = len(self.rx)
        self.vx = np.zeros([n,1])
        self.vy = np.zeros([n,1])
        self.vz = np.zeros([n,1])
        self.x_des = np.zeros([1,3])
        self.y_des = np.zeros([1,3])
        self.z_des = np.zeros([1,3])
        self.x_curr = np.zeros([1,3])
        self.y_curr = np.zeros([1,3])
        self.z_curr = np.zeros([1,3])

        # Set default values for orientation (observed at runtime)
        self.orient = np.zeros([1,3])

        # Set Default mass values for satellite (assume 100 kg satellite, 1x1m)
        mass = 100 # kg
        a = b = c = 1 # m
        Ix = mass*(a**2)/6 # moment of inertia of a cube if center is axis of rotation
        Iy = mass*(b**2)/6
        Iz = mass*(c**2)/6
        self.sat_phys = Physics(Ix,Iy,Iz,0,0,0,np.zeros([1,3]),mass)

        # Set Default physics for reaction wheels
        Iwheel = 0.005 # Standard for small sat reaction wheels (1 Nms at starting speed)
        Iwheelt = 0.0026 # ~1/2 of angular + a small bit
        wheel_speed = 800/60 * np.pi * 2 # 800 RPM in rad/s
        Hvect = np.cross([Iwheel,Iwheelt,Iwheelt],[wheel_speed,0,0])
        self.wheel_x = Physics(Iwheel,Iwheelt,Iwheelt,wheel_speed,0,0,Hvect,2)
        Hvect = np.cross([Iwheelt,Iwheel,Iwheelt],[0,wheel_speed,0])
        self.wheel_y = Physics(Iwheelt,Iwheel,Iwheelt,0,wheel_speed,0,Hvect,2)
        Hvect = np.cross([Iwheelt,Iwheelt,Iwheel],[0,0,wheel_speed])
        self.wheel_z = Physics(Iwheelt,Iwheelt,Iwheel,0,0,wheel_speed,Hvect,2)

        self.setPhys(wheel_speed,2)

        # Initialize controllers
        self.xPID = Controller(1.0/30.0)
        self.yPID = Controller(1.0/30.0)
        self.zPID = Controller(1.0/30.0)

    def setPos(self,rx,ry,rz,index):
        self.rx[index] = rx
        self.ry[index] = ry
        self.rz[index] = rz

    def setVel(self,vx,vy,vz,index=0):
        self.vx[index] = vx
        self.vy[index] = vy
        self.vz[index] = vz

    def setOrient(self):
        # Set new orientation (roll, pitch, yaw)
        x_curr = np.reshape(self.x_curr,(3,1))
        print(x_curr)
        y_curr = np.reshape(self.y_curr,(3,1))
        z_curr = np.reshape(self.z_curr,(3,1))
        Rcurr = np.hstack((x_curr,y_curr,z_curr))
        self.orient = ro.rot2RPY(Rcurr)[:,0]

    def GetPose(self,index):
        pose = [
            [self.rx[index],self.ry[index],self.rz[index]],
            self.orient,
            self.x_des,
            self.y_des,
            self.z_des
        ]
        return pose

    def setPhys(self,wheel_speed,wheel_mass):
        self.sat_phys.Hvect = np.zeros([3,1])
        self.sat_phys.wx = self.sat_phys.wy = self.sat_phys.wz = 0 # Assume satellite starts at 0
        self.wheel_x.mass = wheel_mass
        self.wheel_y.mass = wheel_mass
        self.wheel_z.mass = wheel_mass
        self.wheel_x.wx = wheel_speed
        self.wheel_y.wy = wheel_speed
        self.wheel_z.wz = wheel_speed

class Game:
    loopEnd: float
    lastLoop: float
    loopDelay: float

    def __init__(self, loopEnd, lastLoop, loopDelay):
        self.loopEnd = loopEnd
        self.lastLoop = lastLoop
        self.loopDelay = loopDelay

    def loop(self,currTime):
        self.lastLoop = currTime

    def GetSteps(self):
        steps = int(self.loopEnd/self.loopDelay)
        return steps

'''
Define orientation options
'''
def wrap_angle(angle: float) -> float:
    return (angle + np.pi) % (2 * np.pi) - np.pi

def Mode0(user: User, sat: Satellite):
    # Update satellite angle with desired angles
    defaultX = np.array((1,0,0))
    defaultY = np.array((0,1,0))
    defaultZ = np.array((0,0,1))
    # # TODO: Use quaternions
    sat.xPID.target_pos = user.roll
    sat.yPID.target_pos = user.pitch
    sat.zPID.target_pos = user.yaw
    RMat = ro.rpy2Rot(sat.xPID.target_pos,sat.yPID.target_pos,sat.zPID.target_pos)
    sat.x_des = RMat @ defaultX
    sat.y_des = RMat @ defaultY
    sat.z_des = RMat @ defaultZ

def Mode1(user: User, sat: Satellite,timeStep: float):
    # Update satellite angle based on rate and start time of change
    # deltaT = currTime - user.lastInput
    defaultX = np.array((1,0,0))
    defaultY = np.array((0,1,0))
    defaultZ = np.array((0,0,1))
    sat.xPID.target_pos = sat.xPID.target_pos + user.rollrate*timeStep
    sat.yPID.target_pos = sat.yPID.target_pos + user.pitchrate*timeStep
    sat.zPID.target_pos = sat.zPID.target_pos + user.yawrate*timeStep
    RMat = ro.rpy2Rot(sat.xPID.target_pos,sat.yPID.target_pos,sat.zPID.target_pos)
    # TODO: Use quaternions
    sat.x_des = RMat @ defaultX
    sat.y_des = RMat @ defaultY
    sat.z_des = RMat @ defaultZ

def _norm_row(vec, fallback):
    v = np.asarray(vec, dtype=float).reshape(3)
    n = np.linalg.norm(v)
    if n < 1e-12:
        v = np.asarray(fallback, dtype=float).reshape(3)
        n = np.linalg.norm(v)
    return (v / n).reshape(1, 3)

def _rot_err_vec(R_curr, R_des, prev_axis=None):
    R_err = R_curr.T @ R_des
    vee = 0.5 * np.array([R_err[2,1]-R_err[1,2],
                          R_err[0,2]-R_err[2,0],
                          R_err[1,0]-R_err[0,1]])
    sin_theta = np.linalg.norm(vee)
    cos_theta = np.clip(0.5 * (np.trace(R_err) - 1.0), -1.0, 1.0)
    theta = np.arctan2(sin_theta, cos_theta)

    # Normal case: axis from the skew part (accurate unless sin_theta is ~1e-12)
    if sin_theta > 1e-6:
        return theta * vee / sin_theta

    # Near 0: first-order approximation
    if cos_theta > 0:
        return vee

    # Near pi: axis from the symmetric part, B = (R + I)/2 = n n^T
    B = 0.5 * (R_err + np.eye(3))
    i = np.argmax(np.diag(B))              # most reliable column
    axis = B[:, i] / np.sqrt(B[i, i])

    # Pick a sign once, then stay consistent
    if prev_axis is not None and np.linalg.norm(prev_axis) > 0:
        if axis @ prev_axis < 0:
            axis = -axis
    elif sin_theta > 0 and axis @ vee < 0:
        axis = -axis                       # vee is tiny but its sign is still right
    elif axis[i] < 0:
        axis = -axis                       # fixed convention for an exact 180°

    return np.pi * axis

def Mode2456(user: User, sat: Satellite, index: int):
    r_vec = [sat.rx[index], sat.ry[index], sat.rz[index]]
    v_vec = [sat.vx[index], sat.vy[index], sat.vz[index]]

    r_hat = _norm_row(r_vec, [1.0, 0.0, 0.0])
    # print(f"rhat: {r_hat}")
    v_hat = _norm_row(v_vec, [0.0, 1.0, 0.0])

    if user.mode == 2:      # Nadir
        des_x, des_y = -r_hat, -v_hat
    elif user.mode == 3:    # Antinadir
        des_x, des_y = r_hat, v_hat
    elif user.mode == 4:    # Prograde
        des_x, des_y = v_hat, -r_hat
    elif user.mode == 5:    # Retrograde
        des_x, des_y = -v_hat, r_hat
    else:
        return

    x_hat = _norm_row(des_x, [1.0, 0.0, 0.0])
    y_raw = _norm_row(des_y, [0.0, 1.0, 0.0])

    # Cross products on 1D (3,) views, then store as (1, 3)
    z_hat = _norm_row(np.cross(x_hat.ravel(), y_raw.ravel()), [0.0, 0.0, 1.0])
    y_hat = _norm_row(np.cross(z_hat.ravel(), x_hat.ravel()), [0.0, 1.0, 0.0])

    sat.x_des = x_hat  # shape (1, 3)
    sat.y_des = y_hat  # shape (1, 3)
    sat.z_des = z_hat  # shape (1, 3)

    # Desired rotation matrix [x_des, y_des, z_des] as columns -> shape (3, 3)
    R_des = np.hstack((sat.x_des.T, sat.y_des.T, sat.z_des.T))

    # Current rotation matrix from current orientation
    curr_rpy = np.asarray(sat.orient, dtype=float).ravel()[:3]
    R_curr = ro.rpy2Rot(float(curr_rpy[0]), float(curr_rpy[1]), float(curr_rpy[2]))

    # Attitude error vector in body frame
    e_rot = _rot_err_vec(R_curr, R_des)

    # Set target_pos relative to curr_rpy so (target_pos - curr_rpy) == e_rot
    sat.xPID.target_pos = float(curr_rpy[0] + e_rot[0])
    sat.yPID.target_pos = float(curr_rpy[1] + e_rot[1])
    sat.zPID.target_pos = float(curr_rpy[2] + e_rot[2])

    # print(f"Attitude err (rad) [x, y, z]: {e_rot}")

def step_attitude_physics(sat: Satellite, dt: float, max_wheel_torque: float = 0.5, max_wheel_speed: float = 600.0):
    # Current body angles and angular velocities
    angles = np.asarray(sat.orient, dtype=float).ravel()[:3]
    w_bus = np.array([sat.sat_phys.wx, sat.sat_phys.wy, sat.sat_phys.wz], dtype=float)
    w_wheels = np.array([sat.wheel_x.wx, sat.wheel_y.wy, sat.wheel_z.wz], dtype=float)

    I_bus = np.array([sat.sat_phys.Ix, sat.sat_phys.Iy, sat.sat_phys.Iz], dtype=float)
    I_wheel = np.array([sat.wheel_x.Ix, sat.wheel_y.Iy, sat.wheel_z.Iz], dtype=float)

    controllers = [sat.xPID, sat.yPID, sat.zPID]
    tau_wheels = np.zeros(3)

    # 1. Run cascaded PID per axis -> duty cycle (-100..100) -> wheel torque
    for idx, pid in enumerate(controllers):
        target = float(np.asarray(pid.target_pos).ravel()[0])
        wrapped_err = wrap_angle(target - np.float64(angles[idx]))
        curr_angle = float(angles[idx])
        wrapped_err = float(np.asarray(wrap_angle(target - curr_angle)).item())
        raw_duty = pid.loopPID(target - wrapped_err, current_vel=float(w_bus[idx]))
        # Feed current_pos as (target - wrapped_err) so error_pos equals wrapped_err
        duty = np.float64(raw_duty)
        tau_wheels[idx] = -(duty / 100.0) * max_wheel_torque

    # 2. Update reaction wheel speeds (with speed saturation)
    w_wheels_new = w_wheels + (tau_wheels / I_wheel) * dt
    for idx in range(3):
        if abs(w_wheels_new[idx]) > max_wheel_speed:
            w_wheels_new[idx] = np.clip(w_wheels_new[idx], -max_wheel_speed, max_wheel_speed)
            tau_wheels[idx] = 0.0  # Saturated wheel cannot apply extra torque

    sat.wheel_x.wx, sat.wheel_y.wy, sat.wheel_z.wz = w_wheels_new

    # 3. Update satellite angular velocity (Euler's equation with reaction wheel coupling)
    h_bus = I_bus * w_bus
    h_wheel = I_wheel * w_wheels_new
    gyro_coupling = np.cross(w_bus, h_bus + h_wheel)
    w_bus_dot = (-tau_wheels - gyro_coupling) / I_bus
    w_bus_new = w_bus + w_bus_dot * dt

    sat.sat_phys.wx, sat.sat_phys.wy, sat.sat_phys.wz = w_bus_new
    sat.sat_phys.Hvect = h_bus + h_wheel
    # print(np.linalg.norm(sat.sat_phys.Hvect)) # Confirm conservation

    # 4. Integrate orientation and update current body axes
    angles_new = np.array([wrap_angle(angles[0] + w_bus_new[0] * dt),wrap_angle(angles[1] + w_bus_new[1] * dt),wrap_angle(angles[2] + w_bus_new[2] * dt)])
    sat.orient = angles_new

    R_curr = ro.rpy2Rot(angles_new[0], angles_new[1], angles_new[2])
    sat.x_curr = R_curr @ np.array([1.0, 0.0, 0.0])
    sat.y_curr = R_curr @ np.array([0.0, 1.0, 0.0])
    sat.z_curr = R_curr @ np.array([0.0, 0.0, 1.0])