import numpy as np


def camera_to_base(points):
    """Base-aligned simulated camera coordinates in meters, with identity rotation."""
    return np.asarray(points, dtype=float) + np.array([0.0, 0.050, 0.010])

def get_laser_rotation(T_C_L, dist_vec_cam):
    p_cam_h = np.append(dist_vec_cam, 1.0)
    p_laser = (T_C_L @ p_cam_h)[:3]
    u = p_laser/np.linalg.norm(p_laser)
    
    z_axis = np.array([0.0,0.0,1.0])
    k = np.cross(z_axis,u)
    c = np.dot(z_axis, u)
    
    K = np.array([
        [0.0, -k[2], k[1]],
        [k[2], 0.0, -k[0]],
        [-k[1],k[0],0.0],
    ])
    
    R = np.eye(3)+K+(K@K)/(1.0+c)
    return R

def get_cam_to_laser(T_B_L, T_B_C):
    R_B_L = T_B_L[:3,:3]
    d_B_L = T_B_L[:3,3]
    
    T_L_B = np.eye(4)
    T_L_B[:3,:3] = R_B_L.T
    T_L_B[:3,3]= -R_B_L.T @ d_B_L
    
    T_L_C = T_L_B @ T_B_C
    return T_L_C

def get_target_vec_cam(R, distance):
    z = np.array([0.0,0.0,distance])
    d_cam = R @ z
    return d_cam

def pixel_to_vector(pixel, distance, IntrinsMat):
    import cv2
    point = np.array([pixel], dtype=float)
    x,y = cv2.undistortPoints(point,IntrinsMat,distCoeffs=None)[0,0]
    
    u = np.array([x,y,1.0])
    u = u/np.linalg.norm(u)
    
    z = np.array([0.0,0.0,1.0])
    k = np.cross(z,u)
    c = np.dot(z,u)
    
    kx, ky, kz = k
    K = np.array([
        [0.0,-kz,ky],
        [kz,0.0,-kx],
        [-ky,kx,0.0],
    ])
    R = np.eye(3)+K+(K@K)/(1.0+c)
    
    return distance*u, R
