"""Robo544 geometry and inertial properties in the standard DH frames."""
import numpy as np
import RoboKDC as ro

d1 = d2 = d3 = 0.2
tipDistance = 0.2325


def arm_links():
    """Onshape mass properties in DH frames (kg, m, kg m²). Link 2 includes the upright."""
    com1 = np.array([0, 0.1043363, 0])
    com2 = np.array([0, -0.04583163783384, 0.04583189004391])
    com3 = np.array([0, 0.00868206, 0])

    inertia1 = np.diag([0.000606521, 0.0000150242, 0.000606521])
    inertia2 = np.array([
        [0.001449068410656, 0, 0],
        [0, 0.000732451057992, -0.000414180052788],
        [0, -0.000414180052788, 0.000732449892664],
    ])
    inertia3 = np.diag([5.67095e-6, 2.51911e-6, 5.67095e-6])

    link1 = ro.createLink(0, d1, -np.pi/2, np.array([]), 0, com1, 0.130613, inertia1)
    link2 = ro.createLink(0, d2, np.pi/2, np.array([]), 0, com2, 0.1971769, inertia2)
    link3 = ro.createLink(0, d3, 0, np.array([]), 0, com3, 0.0267655, inertia3)
    return [link1, link2, link3]


def beam_tip(links, angles):
    wrist = ro.dhFwdKine(links, angles)
    return wrist[:3, 3] + tipDistance * wrist[:3, 1]


def inverse_tip(target):
    """Solve the forward-facing branch with positive joint 3 and negative local X."""
    target_x, target_y, height = target
    height -= d1
    radius_sq = target_x**2 + target_y**2
    cosine = (radius_sq + height**2 - d2**2 - d3**2 - tipDistance**2) / (2 * d2 * tipDistance)
    local_y = d2 + tipDistance * cosine
    if abs(cosine) >= 1 or radius_sq <= local_y**2:
        raise ValueError(f"Unreachable or singular beam-tip target in meters: {target}")
    local_x = -np.sqrt(radius_sq - local_y**2)
    wrist = np.arccos(cosine)
    elbow = np.arctan2(local_x, height) + np.arctan2(tipDistance * np.sin(wrist), d3)
    yaw = np.arctan2(target_y, target_x) - np.arctan2(local_y, local_x)
    return np.array([yaw, elbow, wrist])
