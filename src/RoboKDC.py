'''
This file serves to store the most common functions for Robotic Kinematics Dynamics and Control
'''

# TODO: add function help to each function

import numpy as np
from dataclasses import dataclass, field

def theta_clamp(th: float | np.ndarray) -> float | np.ndarray:
    theta = np.atan2(np.sin(th), np.cos(th))
    return theta

def rotZ(theta: float) -> np.ndarray:
    R = [[np.cos(theta), -np.sin(theta), 0],
        [np.sin(theta), np.cos(theta), 0],
        [0, 0, 1]]
    R = np.array(R)
    return R

def rotY(theta: float) -> np.ndarray:
    R = [[np.cos(theta), 0, np.sin(theta)],
        [0, 1, 0],
        [-np.sin(theta), 0, np.cos(theta)]]
    R = np.array(R)
    return R

def rotX(theta: float) -> np.ndarray:
    R = [[1, 0, 0],
        [0, np.cos(theta), -np.sin(theta)],
        [0, np.sin(theta), np.cos(theta)]]
    R = np.array(R)
    return R

def rpy2Rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    R = rotZ(yaw) @ rotY(pitch) @ rotX(roll)
    return R

def rot2RPY(R: np.ndarray) -> np.ndarray:
    tol = 1e-6
    th1 = np.atan2(-R[2,0], np.sqrt(R[0,0]**2 + R[1,0]**2))
    th2 = np.atan2(-R[2,0], -np.sqrt(R[0,0]**2 + R[1,0]**2))
    th = np.zeros([1,2])
    th[0,0] = th1; th[0,1] = th2
    psi = np.zeros([1,2])
    phi = np.zeros([1,2])
    for i in range(0,2):
        c_th = np.cos(th[0,i])
        if abs(c_th) < tol:
            psi[0,i] = 0 # Assume yaw = 0 in degeneracy case
            if th[0,i] > 0:
                # Pitch = +pi/2
                # R(1,2) -> sin(phi), R(1,3) -> cos(phi)
                phi[0,i] = np.atan2(R[0,1],R[0,2])
            else:
                # Pitch = -pi/2
                # Flipped angles
                phi[0,i] = np.atan2(-R[0,1],-R[0,2])
        else:
            # General Case
            phi[0,i] = np.atan2(R[2,1]/c_th, R[2,2]/c_th)
            psi[0,i] = np.atan2(R[1,0]/c_th, R[0,0]/c_th)
    rpy = np.zeros([3,2])
    rpy[[0],:] = phi; rpy[[1],:] = th; rpy[[2],:] = psi
    return rpy

def cpMap(w: np.ndarray) -> np.ndarray:
    w = np.ravel(w)
    X = [[0, -w[2], w[1]],
         [w[2], 0, -w[0]],
         [-w[1], w[0], 0]]
    return np.array(X)

def rot2AngleAxis(R: np.ndarray) -> np.ndarray:
    tol = 1e-6
    # Find theta
    c_th = (np.trace(R)-1)/2.0
    c_th = max(min(c_th, 1),-1) # clamp c_th for numerical stability
    thSol = np.acos(c_th)
    khat = np.zeros([3,1])

    # Handle small angle singularities
    if thSol < tol:
        denom = 2.0
        # Solve for khat
        khat = 1/(denom) * np.array([[R[2,1]-R[1,2]],[R[0,2]-R[2,0]],[R[1,0]-R[0,1]]])
        Omega = khat
        return np.array(Omega)
    elif abs(thSol-np.pi) < tol or abs(np.trace(R)+1) < tol:
        # Handle pi multiples
        # Get largest diagonal
        i = np.argmax([[R[2,1]-R[1,2]],[R[0,2]-R[2,0]],[R[1,0]-R[0,1]]])
        if i == 1:
            khat[0] = np.sqrt((R[0,0] + 1)/2)
            khat[1] = R[0,1] / (2*khat[0])
            khat[2] = R[0,2] / (2*khat[0])
        elif i == 2:
            khat[1] = np.sqrt((R[1,1] + 1)/2)
            khat[0] = R[0,1] / (2*khat[1])
            khat[2] = R[1,2] / (2*khat[1])
        else:
            khat[2] = np.sqrt((R[2,2] + 1)/2)
            khat[0] = R[0,2] / (2*khat[2])
            khat[1] = R[1,2] / (2*khat[2])
        Omega = thSol*khat
        return np.array(Omega)
    else: # General case
        denom = 2*np.sin(thSol)
        khat = 1/(denom) * np.array([[R[2,1]-R[1,2]],[R[0,2]-R[2,0]],[R[1,0]-R[0,1]]])
        Omega = thSol*khat
        return np.array(Omega)

def angleAxis2Rot(Omega: np.ndarray) -> np.ndarray:
    tol = 1e-6
    Omega = np.ravel(Omega)
    # Angle is the magnitude of Omega (Omega = th*khat)
    th = np.linalg.norm(Omega)
    # Deal with zero vector edge case -> identity matrix
    if th < tol:
        R = np.eye(3)
        return R
    # Otherwise do general case
    khat = Omega/th
    khat = khat/np.linalg.norm(khat) # force normality
    k1 = khat[0]; k2 = khat[1]; k3 = khat[2]
    R = [[(k1**2)*(1-np.cos(th))+np.cos(th), k1*k2*(1-np.cos(th))-k3*np.sin(th), k1*k3*(1-np.cos(th))+k2*np.sin(th)],
        [k1*k2*(1-np.cos(th))+k3*np.sin(th), (k2**2)*(1-np.cos(th))+np.cos(th), k2*k3*(1-np.cos(th))-k1*np.sin(th)],
        [k1*k3*(1-np.cos(th))-k2*np.sin(th), k2*k3*(1-np.cos(th))+k1*np.sin(th), (k3**2)*(1-np.cos(th))+np.cos(th)]]
    return np.array(R)

def rot2Quat(R: np.ndarray) -> np.ndarray:
    tR = np.trace(R)
    if tR > 0:
        q0 = np.sqrt((1+tR)/4)
        q1 = (R[2,1]-R[1,2])/(4*q0)
        q2 = (R[0,2]-R[2,0])/(4*q0)
        q3 = (R[1,0]-R[0,1])/(4*q0)
    else:
        # Get largest diagonal elements and avoid divide by zero erros
        i = np.argmax([R[0,0],R[1,1],R[2,2]])
        if i == 1:
            q1 = np.sqrt(1 + R[0,0] - R[1,1] - R[2,2])/2.0
            q0 = (R[2,1] - R[1,2])/(4*q1)
            q2 = (R[0,1] + R[1,0])/(4*q1)
            q3 = (R[0,2] + R[2,0])/(4*q1)
        elif i == 2:
            q2 = np.sqrt(1 - R[0,0] + R[1,1] - R[2,2])/2.0
            q0 = (R[0,2] - R[2,0])/(4*q2)
            q1 = (R[0,1] + R[1,0])/(4*q2)
            q3 = (R[1,2] + R[2,1])/(4*q2)
        else:
            q3 = np.sqrt(1 - R[0,0] - R[1,1] + R[2,2])/2.0
            q0 = (R[1,0] - R[0,1])/(4*q3)
            q1 = (R[0,2] + R[2,0])/(4*q3)
            q2 = (R[1,2] + R[2,1])/(4*q3)
    Q = np.array([[q0],[q1],[q2],[q3]])
    Q = Q/np.linalg.norm(Q) # Force normality to account for error accum
    return np.array(Q)

def quat2Rot(Q: np.ndarray) -> np.ndarray:
    Q = np.ravel(Q)
    q0 = Q[0]; q1 = Q[1]; q2 = Q[2]; q3 = Q[3]
    R = [[1-2*(q2**2)-2*(q3**2), 2*q1*q2-2*q0*q3, 2*q1*q3+2*q0*q2],
        [2*q1*q2+2*q0*q3, 1-2*(q1**2)-2*(q3**2), 2*q2*q3-2*q0*q1],
        [2*q1*q3-2*q0*q2, 2*q2*q3+2*q0*q1, 1-2*(q1**2)-2*(q2**2)]]
    return np.array(R)

def transform2Twist(H: np.ndarray) -> np.ndarray:
    tol = 1e-6
    R = H[1:3,1:3]; d = H[1:3,4]
    Omega = rot2AngleAxis(R)
    th = np.linalg.norm(Omega)
    if th < tol: # Pure translation case
        v = d
    else: # General case
        khat = Omega/th
        khat = khat/np.linalg.norm(khat) # Force normality
        v = (
            np.sin(th)/(2*(1-np.cos(th))) * np.eye(3) + 
            (2*(1-np.cos(th))-th*np.sin(th))/(2*th*(1-np.cos(th))) * 
            (khat @ np.transpose(khat)) - 1/2*cpMap(khat)
        ) @ d
    t = np.zeros([6,1])
    t[0:2] = v; t[3:5] = Omega
    return np.array(t)

def twist2Transform(t: np.ndarray) -> np.ndarray:
    t = np.ravel(t)
    tol = 1e-6
    v = t[0:2]; Omega = t[3:5]
    H = np.eye(4)
    th = np.linalg.norm(Omega)
    khat = Omega/th
    khat = khat/np.linalg.norm(khat) # Force normality
    # Pure translation case
    if th < tol:
        R = np.eye(3)
        d = v
    else: # General case
        R = (
            np.eye(3)*np.cos(th)+np.sin(th)*cpMap(khat)+
            (1-np.cos(th))*(khat @ np.transpose(khat))
        )
        d = ((np.eye(3)-R) @ cpMap(khat) + Omega @ np.transpose(khat)) @ v
    H[0:2,0:2] = R
    H[1:3,4] = d
    return H

def multiplyQuat(Q_left: np.ndarray, Q_right: np.ndarray) -> np.ndarray:
    q = np.zeros([3,1]); p = np.zeros([3,1])
    q0 = Q_left[0]; q[:,[0]] = Q_left[1:]
    p0 = Q_right[0]; p[:,[0]] = Q_right[1:]
    q_out0 = p0*q0 - q.T @ p
    q_im = p0*q + q0*p - cpMap(p) @ q
    q_out = np.zeros([4,1])
    q_out[0] = q_out0
    q_out[1:,[0]] = q_im
    return q_out

def pq2DualQuat(pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    tol = 1e-6
    Q = np.zeros([8,1]) # Flatten array
    t = pos.reshape(-1,1); H = quat.reshape(-1,1)
    T = np.zeros([4,1]); T[1:4] = t[:]
    sin_half_th = np.linalg.norm(H[1:4])
    if np.linalg.norm(t) < tol: # No translation case
        Q[0:4] = H
    elif sin_half_th < tol: # No rotation case
        Q[0:4] = np.array([[1],[0],[0],[0]]) # Unit Quaternion
        Q[5:] = t/2.0 # Zero real part
    else: # General case
        Q[0:4] = H
        Q[4:] = multiplyQuat(T,H)/2.0
    return Q

def dualQuat2PQ(dual_quat: np.ndarray) -> np.ndarray:
    dual_quat = dual_quat.reshape(-1,1)
    P = dual_quat[0:4].copy()
    Q = dual_quat[4:]
    quat = P.copy()
    pConj = P.copy(); pConj[1:] = -pConj[1:]
    T = 2*multiplyQuat(Q,pConj)
    pos = T[1:4]
    pq = np.zeros([7,1])
    pq[0:3] = pos; pq[3:] = quat
    return pq

def multiplyDualQuat(dq_left: np.ndarray, dq_right: np.ndarray) -> np.ndarray:
    dq_left = dq_left.reshape(-1,1); dq_right = dq_right.reshape(-1,1)
    P_left = dq_left[0:4]; P_right = dq_right[0:4] # rotation quats
    Q_left = dq_left[4:]; Q_right = dq_right[4:]
    rot = multiplyQuat(P_left,P_right)
    disp = multiplyQuat(P_left,Q_right) + multiplyQuat(Q_left,P_right)
    dual_quat = np.zeros([8,1])
    dual_quat[0:4] = rot
    dual_quat[4:] = disp
    return dual_quat

def dhTransform(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
    # Initialize all 4 4x4 terms
    term1 = np.eye(4); term2 = np.eye(4)
    term3 = np.eye(4); term4 = np.eye(4)
    # Insert appropriate translation or rotation into blank 4x4 term
    term1[0:3,[3]] = np.array([[0],[0],[d]])
    term2[0:3,0:3] = rotZ(theta)
    term3[0:3,[3]] = np.array([[a],[0],[0]],ndmin=2)
    term4[0:3,0:3] = rotX(alpha)
    # Combine all terms
    H = term1 @ term2 @ term3 @ term4
    return H

# TODO: Fix indices in the following functions:

@dataclass
class Link:
    a: float
    d: float | np.ndarray
    alpha: float
    theta: float | np.ndarray
    offset: float
    com: np.ndarray
    mass: float
    intertia: float
    isRotary: int

def createLink(a: float,d: float | np.ndarray,alpha: float,theta: float | np.ndarray,offset: float,centOfMass,mass: float,inertia: float) -> Link:
    if type(d) == np.ndarray and len(np.array(d)) == 0:
        isRotary = 0
    elif type(theta) == np.ndarray and len(np.array(theta)) == 0:
        isRotary = 1
    else:
        isRotary = -1
    L = Link(a,d,alpha,theta,offset,centOfMass,mass,inertia,isRotary)
    return L

def dhFwdKine(linkList: list[Link], paramList: np.ndarray) -> np.ndarray:
    N = len(linkList)
    T = np.eye(4); d_list = np.zeros([3,N]); 
    w_list = np.zeros([3,N+1]); z_list = np.zeros([3,N])
    ddot_list = np.zeros([3,N])
    w_total = [[0],[0],[0]]
    v_total = [[0],[0],[0]]
    for i in range(1,N):
        myLink = linkList[i]
        d_list[:,i]= T[1:3,4]
        z_list[:,i] = T[1:3,3]
        if myLink.isRotary == 1:
            myLink.theta = paramList[i]-myLink.offset
        elif myLink.isRotary == 0:
            myLink.d = paramList[i]-myLink.offset
        if i == 1:
            q_dot = 0
        else:
            q_dot = paramList[i] - paramList[i-1]
        if myLink.isRotary == 1:
            w_total = w_total + q_dot*z_list[:,i]
        else:
            w_total = w_total
        w_list[:,i] = w_total
        myT = dhTransform(myLink.a,float(myLink.d),myLink.alpha,float(myLink.theta))
        v_total = v_total + np.cross(w_total,(myT[1:3,1:3]*myT[1:3,4]))
        if myLink.isRotary == 0:
            v_total = v_total + q_dot*z_list[:,i]
        ddot_list[:,i] = v_total
        T = T*myT
    return T

def abbInvKine(T_des: np.ndarray, th_last: np.ndarray = np.array([])) -> list:
    # Do inverse kinematics
    reachable = True
    ikinThetas = np.zeros([6,8])
    dh_table =  [[0, 0.290, -np.pi/2, 0],
                [0.270, 0, 0, np.pi/2],
                [0.070, 0, -np.pi/2, 0],
                [0, 0.302, np.pi/2, 0],
                [0, 0, -np.pi/2, 0],
                [0, 0.072, 0, 0]]
    dh_table = np.array(dh_table)

    # Get r from transformation matrix
    T = T_des
    R = T[1:3,1:3]
    p = T[1:3,4]
    pw = p - dh_table[6,2] * R[1:3,3]
    r_sq = pw[1]**2 + pw[2]**2
    r = np.sqrt(r_sq)
    d2 = dh_table[2,2]
    if r < abs(d2):
        reachable = False
    # Rewrite of my work from HW 5 to not just be a fat block
    # Solve for theta 1
    phi = np.atan2(d2, np.sqrt(r^2 - d2^2))
    th11 = np.atan2(pw(2), pw(1)) - phi
    th12 = np.atan2(pw(2), pw(1)) + phi + np.pi
    
    th1vals = [th11, th12]
    th_indx = 1

    for t1 in th1vals:
        t1 = theta_clamp(t1)

        # Solve for theta 3
        planar_x = pw(1)*np.cos(t1) + pw(2)*np.sin(t1)
        planar_z = pw(3) - dh_table[1,2]

        d13_sq = planar_x**2 + planar_z**2
        L2 = dh_table[2,1]
        L3 = np.sqrt(dh_table[3,1]**2 + dh_table[4,2]**2)
        beta = np.atan2(dh_table[4,2], dh_table[3,1])

        cos_th3 = (d13_sq - L2^2 - L3^2)/(2*L2*L3)
        if abs(cos_th3) > 1:
            reachable = False
            #cos_th3 = min(max(-1,cos_th3),1)

        sin_th3_1 = np.sqrt(max(0,1-cos_th3^2)); # Trig identity
        sin_th3_2 = -sin_th3_1

        th31 = np.atan2(sin_th3_1, cos_th3) - beta
        th32 = np.atan2(sin_th3_2, cos_th3) - beta

        th3vals = [th31,th32]

        for t3 in th3vals:
            t3 = theta_clamp(t3)

            # Solve for theta 2
            gamma = np.atan2(L3*np.sin(t3 + beta), L2 + L3*np.cos(t3 + beta))
            t2 = np.atan2(-planar_z, planar_x) - gamma
            t2 = theta_clamp(t2)

            T0_1 = dhTransform(dh_table[1,1], dh_table[1,2], dh_table[1,3], float(t1))
            T1_2 = dhTransform(dh_table[2,1], dh_table[2,2], dh_table[2,3], float(t2))
            T2_3 = dhTransform(dh_table[3,1], dh_table[3,2], dh_table[3,3], float(t3))
            T0_3 = T0_1*T1_2*T2_3
            R0_3 = T0_3[1:3,1:3]

            R3_6 = R0_3.T*R

            # Deal with wrist angles
            th51 = np.atan2(np.sqrt(R3_6[1,3]**2 + R3_6[2,3]**2), R3_6[3,3])
            th52 = np.atan2(-np.sqrt(R3_6[1,3]**2 + R3_6[2,3]**2), R3_6[3,3])

            th5vals = [th51,th52]

            for t5 in th5vals:
                if abs(np.sin(t5)) < 1e-6:
                    # Singularity
                    t4 = 0
                    t6 = np.atan2(-R3_6[2,1], R3_6[1,1])
                else:
                    if t5 < 0:
                        t4 = np.atan2(R3_6[2,3], R3_6[1,3])
                        t6 = np.atan2(R3_6[3,2], -R3_6[3,1])
                    else:
                        t4 = np.atan2(-R3_6[2,3], -R3_6[1,3])
                        t6 = np.atan2(-R3_6[3,2], R3_6[3,1])
                
                t4 = theta_clamp(t4)
                t5 = theta_clamp(t5)
                t6 = theta_clamp(t6)

                thetas = [t1,t2,t3,t4,t5,t6]
                thetas[2] = theta_clamp(thetas[2] + dh_table[2,4])

                if th_indx <= 8:
                    ikinThetas[:,th_indx] = thetas[:]
                    th_indx = th_indx + 1

    if len(th_last) == 0:
        th1 = ikinThetas[1,:].T; th2 = ikinThetas[2,:].T
        th3 = ikinThetas[3,:].T; th4 = ikinThetas[4,:].T
        th5 = ikinThetas[5,:].T; th6 = ikinThetas[6,:].T
    else:
        errors = np.zeros([1,8])
        for th in range(1,8):
            errors[th] = np.mean(abs(theta_clamp(ikinThetas[:,th])-theta_clamp(th_last)))
        indx = np.argmin(errors)
        # Align with last by when offset
        for ang in range(1,6):
            if np.mod(abs(ikinThetas[ang,indx]-th_last[ang]),np.pi) < 0.1 or abs(np.mod(abs(ikinThetas[ang,indx]-th_last[ang]),np.pi)-np.pi) < 0.1:
                if ikinThetas[ang,indx]-th_last[ang] < 0:
                    while abs(ikinThetas[ang,indx]-th_last[ang]) > 0.1:
                        ikinThetas[ang,indx] = ikinThetas[ang,indx] + np.pi
                elif ikinThetas[ang,indx]-th_last[ang] > 0:
                    while abs(ikinThetas[ang,indx]-th_last[ang]) > 0.1:
                        ikinThetas[ang,indx] = ikinThetas[ang,indx] - np.pi

        th1 = ikinThetas[1,indx]; th2 = ikinThetas[2,indx]
        th3 = ikinThetas[3,indx]; th4 = ikinThetas[4,indx]
        th5 = ikinThetas[5,indx]; th6 = ikinThetas[6,indx]
    return [th1, th2, th3, th4, th5, th6, reachable]

def velocityJacobian(linkList: list[Link], paramList: np.ndarray, paramRateList: np.ndarray = np.array([])) -> np.ndarray:
    N = len(linkList)
    T = np.eye(4); d_list = np.zeros([3,N]); 
    w_list = np.zeros([3,N+1]); z_list = np.zeros([3,N])
    ddot_list = np.zeros([3,N])
    w_total = [[0],[0],[0]]
    v_total = [[0],[0],[0]]
    ratePresent = False
    for i in range(1,N):
        myLink = linkList[i]
        d_list[:,i]= T[1:3,4]
        z_list[:,i] = T[1:3,3]
        if myLink.isRotary == 1:
            myLink.theta = paramList[i]-myLink.offset
        elif myLink.isRotary == 0:
            myLink.d = paramList[i]-myLink.offset
        if len(paramRateList) == 0:
            ratePresent = False
            JvDot = np.ndarray([])
            q_dot = 0
        else:
            q_dot = paramRateList[i]
            ratePresent = True
        if myLink.isRotary == 1:
            w_total = w_total + q_dot*z_list[:,i]
        else:
            w_total = w_total
        w_list[:,i] = w_total
        myT = dhTransform(myLink.a,float(myLink.d),myLink.alpha,float(myLink.theta))
        v_total = v_total + np.cross(w_total,(myT[1:3,1:3]*myT[1:3,4]))
        if myLink.isRotary == 0:
            v_total = v_total + q_dot*z_list[:,i]
        ddot_list[:,i] = v_total
        T = T*myT
    Jv = np.zeros([6,N])
    if ratePresent: JvDot = np.zeros([6,N]) 
    else: JvDot = np.array([])
    d_total = T[1:3,4]
    for i in range(1,N):
        myLink = linkList[i]
        if ratePresent:
            if myLink.isRotary == 1:
                JvDot[:,i] =   [
                    [np.cross(np.cross(w_list[:,i],z_list[:,i]),(d_total-d_list[:,i])) + np.cross(z_list[:,i],(v_total-ddot_list[:,i]))],
                    [np.cross(w_list[:,i],z_list[:,i])]
                    ]
            else:
                JvDot[:,i] = [[np.cross(w_list[:,i],z_list[:,i])],[np.zeros([3,1])]]
        if myLink.isRotary == 1:
            Jv[:,i] = [
                [np.cross(z_list[:,i],(d_total-d_list[:,i]))],
                [z_list[:,i]]
            ]
        else:
            Jv[:,i] = [[z_list[:,i]],[np.zeros([3,1])]]
    return np.array([Jv,JvDot])