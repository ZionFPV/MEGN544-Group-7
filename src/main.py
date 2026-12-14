import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import RoboKDC as ro
import Dynamics as d
from Arm import arm_links, beam_tip, inverse_tip
from CameraTrans import camera_to_base

linkList = arm_links()
boundary_conditions = ro.Boundary_Conditions(bla=np.array([0, 0, 9.81]))
ROOT = Path(__file__).resolve().parents[1]
HZ = 60
PLAN_STRIDE = 6
PLAYBACK_HEADER = "time_s,j1_rad,j2_rad,j3_rad,target_x_m,target_y_m,target_z_m"
DYNAMICS_HEADER = (
    "time_s,q1_rad,q2_rad,q3_rad,dq1_rad_s,dq2_rad_s,dq3_rad_s,"
    "ddq1_rad_s2,ddq2_rad_s2,ddq3_rad_s2,tau1_Nm,tau2_Nm,tau3_Nm,"
    "actual_q1_rad,actual_q2_rad,actual_q3_rad,command1_Nm,command2_Nm,command3_Nm,tip_error_m"
)


def forward_acceleration(angles, rates, torque):
    bias = ro.newtonEuler(linkList, angles, rates, np.zeros(3), boundary_conditions).ravel()
    massMatrix = np.column_stack([
        ro.newtonEuler(linkList, angles, rates, axis, boundary_conditions).ravel() - bias
        for axis in np.eye(3)
    ])
    return np.linalg.solve(massMatrix, torque - bias)


def run_simulation():
    observations = np.loadtxt(ROOT / "CameraTargets.csv", delimiter=",", skiprows=1, ndmin=2)
    if observations.shape[1] != 4 or observations[0, 0] != 0:
        raise ValueError("Expected camera time, x, y, z starting at zero")
    duration = observations[-1, 0]
    steps = round(duration * HZ)
    if steps <= 0 or steps % PLAN_STRIDE or not np.isclose(steps / HZ, duration):
        raise ValueError("Duration must be a positive multiple of 0.1 s")

    ticks = np.arange(steps + 1)
    time_vect = ticks / HZ
    cameraPoints, _, _ = ro.constAccelInterp(time_vect, observations, 0.25)
    
    R_B_C = np.zeros((len(time_vect),3,3))
    for i,t in enumerate(time_vect):
        ang = np.deg2rad(15.0)*np.sin(2.0*np.pi*t/duration)
        R_B_C[i] = ro.rpy2Rot(0.0,0.0,ang)
    
    targets = camera_to_base(cameraPoints, R_B_C)
    waypoints = np.unwrap([inverse_tip(point) for point in targets[::PLAN_STRIDE]], axis=0)
    trajectory = np.column_stack((ticks[::PLAN_STRIDE], waypoints))
    positions, velocities, accelerations = ro.constAccelInterp(ticks, trajectory, 0.5)
    velocities *= HZ
    accelerations *= HZ**2

    controller = d.RoboController(1 / HZ, 3)
    controller.setGain(144 * np.eye(3), 24 * np.eye(3))
    angles = positions[0].copy()
    rates = np.zeros(3)
    dynamics, playback = [], []
    for step, time in enumerate(time_vect):
        paramList = positions[step]
        paramListDot = velocities[step]
        paramListDDot = accelerations[step]
        jointTorques = ro.newtonEuler(linkList, paramList, paramListDot, paramListDDot, boundary_conditions)
        controller.updateParams(paramList, paramListDot, angles, rates)
        commandAccel = paramListDDot + controller.stepPID()
        command = ro.newtonEuler(linkList, angles, rates, commandAccel, boundary_conditions).ravel()
        error = np.linalg.norm(beam_tip(linkList, angles) - targets[step])
        dynamics.append([time, *paramList, *paramListDot, *paramListDDot, *jointTorques.ravel(), *angles, *command, error])
        playback.append([time, *(-angles), *targets[step]])
        if step < steps:
            actualAccel = forward_acceleration(angles, rates, command)
            angles += rates / HZ + 0.5 * actualAccel / HZ**2
            rates += actualAccel / HZ
    return np.asarray(playback), np.asarray(dynamics)


def save_csv(path, rows, header):
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / path.name
        with temp.open("w", newline="") as file:
            np.savetxt(file, rows, delimiter=",", header=header, comments="", fmt="%.12g")
        temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path)
    project = parser.parse_args().project
    if project and not (project / "Scripts/Robo544Playback.py").is_file():
        parser.error("Select the Robo544 project folder")

    playback, dynamics = run_simulation()
    if not np.isfinite(playback).all() or not np.isfinite(dynamics).all():
        raise ValueError("Nonfinite simulation results")
    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    save_csv(output / "Dynamics.csv", dynamics, DYNAMICS_HEADER)
    save_csv(output / "JointTrajectory.csv", playback, PLAYBACK_HEADER)
    if project:
        save_csv(project / "Scripts/JointTrajectory.csv", playback, PLAYBACK_HEADER)
        print(f"Updated {project / 'Scripts/JointTrajectory.csv'}")
    print(f"{len(playback)} samples over {playback[-1, 0]:g} s at {HZ} Hz")
    print("Peak absolute reference torques (N m):", np.abs(dynamics[:, 10:13]).max(axis=0))
    print(f"Maximum beam-tip error: {1000 * dynamics[:, -1].max():.4f} mm")
