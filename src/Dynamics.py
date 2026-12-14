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
    output: float # output duty cycle
    max_vel: float # maximum angular velocity (pi rad/s = 100)

    def __init__(self, update_period, max_vel=0.05):
        self.update_period = update_period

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

    def setGain(self,Kp_pos: float,Ki_pos: float,Kd_pos: float,Kp_vel: float,Ki_vel: float,Kd_vel: float):
        # Set Position PID Gains
        self.Kp_pos = Kp_pos
        self.Ki_pos = Ki_pos
        self.Kd_pos = Kd_pos

        # Set Velocity PID Gains
        self.Kp_vel = Kp_vel
        self.Ki_vel = Ki_vel
        self.Kd_vel = Kd_vel

    def _clamp(self, val, low, high):
        return np.float64(np.maximum(low,np.minimum(high,val)))

    def _step_pid(self, error, last_error, i_term, kp, ki, kd, i_limit, out_low, out_high):
        p = kp * error
        i_term = self._clamp(i_term + ki * error * self.update_period, -i_limit, i_limit)
        d = kd * ((error - last_error) / self.update_period)
        out = self._clamp(p + i_term + d, out_low, out_high)
        return out, i_term, error

    def loopPID(self, current_val, current_vel=None):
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

class RoboController:
    Kp: np.ndarray # P term gain
    Kd: np.ndarray # D term gain
    target_param: np.ndarray # Position setpoint
    target_paramDot: np.ndarray # Velocity setpoint
    current_param: np.ndarray
    current_paramDot: np.ndarray
    update_period: float # Update Period (s)
    n_links: int # number of links present
    tau_out: np.ndarray

    def __init__(self, update_period, n_links):
        self.update_period = update_period
        self.n_links = n_links

        self.Kp = np.zeros((n_links, n_links))
        self.Kd = np.zeros((n_links, n_links))
        self.target_param = np.zeros((self.n_links,1))
        self.target_paramDot = np.zeros((self.n_links,1))
        self.current_param = np.zeros((self.n_links,1))
        self.current_paramDot = np.zeros((self.n_links,1))
        self.tau_out = np.zeros_like(self.target_param)

    def setGain(self,Kp: np.ndarray,Kd: np.ndarray):
        # Set Parameter PID Gains
        self.Kp = Kp
        self.Kd = Kd

    def stepPID(self, out_low=-100.0, out_high=100.0):
        """Return joint-space PD feedback in the units defined by the gains."""
        position = self.Kp @ (self.target_param - self.current_param)
        velocity = self.Kd @ (self.target_paramDot - self.current_paramDot)
        self.tau_out = np.clip(position + velocity, out_low, out_high)
        return self.tau_out

    def updateParams(self,q_des: np.ndarray,qdot_des: np.ndarray,q: np.ndarray,qdot: np.ndarray):
        self.target_param = q_des
        self.target_paramDot = qdot_des
        self.current_param = q
        self.current_paramDot = qdot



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

class Robot:
    linkList: list[ro.Link] # list of robot links [3]
    n_steps: int # number of steps in interpolated path
    th_des: np.ndarray # array of desired joint angles [3xN steps]
    th_cur: np.ndarray # array of current joint angles [3x1]
    tau_joints: np.ndarray # array of current joint torques
    joint1: Controller # Joint 1 PID controller
    joint2: Controller # Joint 2 PID controller
    joint3: Controller # Joint 3 PID controller

    def __init__(self, n_steps):
        self.n_steps = n_steps
        self.th_des = np.zeros((3,n_steps))
        self.th_cur = np.zeros((3,1))
        self.tau_joints = np.zeros((3,1))
        self.joint1 = Controller(1.0/30.0)
        self.joint1.setGain(5.0,0,0,500.0,0,0)
        self.joint2 = Controller(1.0/30.0)
        self.joint2.setGain(5.0,0,0,500.0,0,0)
        self.joint3 = Controller(1.0/30.0)
        self.joint3.setGain(5.0,0,0,500.0,0,0)


    
'''
Define orientation options
'''

def step_joint_physics(linkList: list[ro.Link], paramList: np.ndarray, paramRateList: np.ndarray, dt: np.ndarray, max_joint_torque: float = 0.5, max_joint_speed: float = 600.0):
    # Set current joint angles and angular velocities
    for idx, link in enumerate(linkList):
        if link.isRotary == 1: # Rotary Link
            sp = link.theta
        elif link.isRotary == 0: # Prismatic Link
            sp = link.d
        else:
            return # static link

    
    # # Current body angles and angular velocities
    # angles = np.asarray(sat.orient, dtype=float).ravel()[:3]
    # w_bus = np.array([sat.sat_phys.wx, sat.sat_phys.wy, sat.sat_phys.wz], dtype=float)
    # w_wheels = np.array([sat.wheel_x.wx, sat.wheel_y.wy, sat.wheel_z.wz], dtype=float)

    # I_bus = np.array([sat.sat_phys.Ix, sat.sat_phys.Iy, sat.sat_phys.Iz], dtype=float)
    # I_wheel = np.array([sat.wheel_x.Ix, sat.wheel_y.Iy, sat.wheel_z.Iz], dtype=float)

    # controllers = [sat.xPID, sat.yPID, sat.zPID]
    # tau_wheels = np.zeros(3)

    # # 1. Run cascaded PID per axis -> duty cycle (-100..100) -> wheel torque
    # for idx, pid in enumerate(controllers):
    #     target = float(np.asarray(pid.target_pos).ravel()[0])
    #     wrapped_err = wrap_angle(target - np.float64(angles[idx]))
    #     curr_angle = float(angles[idx])
    #     wrapped_err = float(np.asarray(wrap_angle(target - curr_angle)).item())
    #     raw_duty = pid.loopPID(target - wrapped_err, current_vel=float(w_bus[idx]))
    #     # Feed current_pos as (target - wrapped_err) so error_pos equals wrapped_err
    #     duty = np.float64(raw_duty)
    #     tau_wheels[idx] = -(duty / 100.0) * max_wheel_torque

    # # 2. Update reaction wheel speeds (with speed saturation)
    # w_wheels_new = w_wheels + (tau_wheels / I_wheel) * dt
    # for idx in range(3):
    #     if abs(w_wheels_new[idx]) > max_wheel_speed:
    #         w_wheels_new[idx] = np.clip(w_wheels_new[idx], -max_wheel_speed, max_wheel_speed)
    #         tau_wheels[idx] = 0.0  # Saturated wheel cannot apply extra torque

    # sat.wheel_x.wx, sat.wheel_y.wy, sat.wheel_z.wz = w_wheels_new

    # # 3. Update satellite angular velocity (Euler's equation with reaction wheel coupling)
    # h_bus = I_bus * w_bus
    # h_wheel = I_wheel * w_wheels_new
    # gyro_coupling = np.cross(w_bus, h_bus + h_wheel)
    # w_bus_dot = (-tau_wheels - gyro_coupling) / I_bus
    # w_bus_new = w_bus + w_bus_dot * dt

    # sat.sat_phys.wx, sat.sat_phys.wy, sat.sat_phys.wz = w_bus_new
    # sat.sat_phys.Hvect = h_bus + h_wheel
    # # print(np.linalg.norm(sat.sat_phys.Hvect)) # Confirm conservation

    # # 4. Integrate orientation and update current body axes
    # angles_new = np.array([wrap_angle(angles[0] + w_bus_new[0] * dt),wrap_angle(angles[1] + w_bus_new[1] * dt),wrap_angle(angles[2] + w_bus_new[2] * dt)])
    # sat.orient = angles_new

    # R_curr = ro.rpy2Rot(angles_new[0], angles_new[1], angles_new[2])
    # sat.x_curr = R_curr @ np.array([1.0, 0.0, 0.0])
    # sat.y_curr = R_curr @ np.array([0.0, 1.0, 0.0])
    # sat.z_curr = R_curr @ np.array([0.0, 0.0, 1.0])
