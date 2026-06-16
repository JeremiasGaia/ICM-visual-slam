#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov  8 16:24:52 2024

@author: jeremias
"""
import numpy as np
from numba import njit
from scipy.optimize import minimize, fmin, check_grad
from scipy.spatial.transform import Rotation as Rota
import ICMTools_3D_corregido as icm
import matplotlib.pyplot as plt
from ICMTools_3D_corregido import PointCloudFIFO
from scipy.spatial import KDTree
import open3d as o3d
from collections import deque
import matplotlib.pyplot as plt


CAM_HEIGHT = 0.3 # 0.4 = 40 cm
SCALE_CONSTANT_OBS = 1e-3 #0.01


def cam2WorldPoints(pointCloud, transform):
    
    ctW= np.array([[1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0]])
   
    t = transform[:3,3]
    R = transform[:3,:3]
    
    R_W  = ctW @ R @ ctW.T #ctW cam to world
    t_W  = ctW @ t
    
    f_pcloud = pointCloud[pointCloud[:, 2] < 5] #filter far away points
  
    pcloud_W = f_pcloud @ R_W.T + t_W
    
    retval = np.zeros(pcloud_W.shape)
    
    # retval = pcloud_W[pcloud_W[:, 2] < 3]
    
    retval[:,0] = pcloud_W[:,0]
    retval[:,1] = pcloud_W[:,2]
    retval[:,2] = -pcloud_W[:,1]
        
    return retval

@njit
def insert_measurement(arr, new_values):
    """Shifts values in the array to the left and inserts new values at the end.
    
    Args:
        arr: The input array.
        new_values: The new values to be inserted.

    Returns:
        The modified array.
    """

    for i in range(arr.shape[1] - 1):
        arr[:, i] = arr[:, i + 1]
    arr[:, -1] = new_values
    
    return arr

@njit(cache=True)
def angleRectification(x, epsilon=1e-5):
    """
    Ajusta un único ángulo para que esté en un rango seguro 
    
    Parameters:
    x (float): Ángulo en radianes.
    epsilon (float): Desplazamiento para alejar valores de +-pi/2 + k*pi.
    
    Returns:
    float: Ángulo ajustado a valores seguros.
    """
    # Reducir el ángulo al rango [-pi/2, pi/2]
    x_mod_pi = (x + np.pi / 2) % np.pi - np.pi / 2
    
    # Ajustar si está cerca de los límites +-pi/2
    if abs(x_mod_pi) < epsilon:
        x_mod_pi = np.sign(x_mod_pi) * epsilon
    
    return x_mod_pi


@njit(cache=True)
def getRotationMatrixZAxis(angle_radians):
    R = np.array([
        [np.cos(angle_radians), -np.sin(angle_radians), 0.0],
        [np.sin(angle_radians), np.cos(angle_radians), 0.0],
        [0.0, 0.0, 1.0]
    ])
    return R

@njit(cache=True)
def getRotCancellationMatrix(angle_radians):
    R = np.array([
        [np.cos(angle_radians),      np.sin(angle_radians), 0.0],
        [-np.sin(angle_radians)+0.0, np.cos(angle_radians), 0.0],
        [    0.0                   ,         0.0          , 1.0]
    ])
    return R



@njit
def calcContinuityPotential(pose_array, x_t):
    """
    arrays have the following structure
    
    pose
    
    [x(t-2) x(t-1)]
    [y(t-2) y(t-1)]
    [theta(t-2) theta(t-1)]
    
    memoria de saltos odomérticos 
    [x(t-1) x(t)]
    [y(t-1) y(t)]
    [theta(t-1) theta(t)]
    
    
    x_t = [x(t)]
          [y(t)]
          [theta(t)]
     
    
    """
    Rt_2 = getRotCancellationMatrix( pose_array[2,0] ) # R(t-2)
    Rt_1 = getRotCancellationMatrix( pose_array[2,1] ) # R(t-1)
    
                          # pose(t-1)        pose(t-2)                              pose(t)   pose(t-1)
    cont_potential = ( Rt_2 @ (pose_array[:,1] - pose_array[:,0] ) ) - ( Rt_1 @ (     x_t - pose_array[:,1] ))
    
    return cont_potential



@njit
def calcOdometryPotential(pose_array, odometry_array, x_t):
    """
    arrays have the following structure
    
    pose
    
    [x(t-2) x(t-1)]
    [y(t-2) y(t-1)]
    [theta(t-2) theta(t-1)]
    
    memoria de saltos odomérticos 
    [x(t-1) x(t)]
    [y(t-1) y(t)]
    [theta(t-1) theta(t)]
    
    
    x_t = [x(t)]
          [y(t)]
          [theta(t)]
     
    
    """
    Rt_1     = getRotCancellationMatrix( pose_array[2,1] )     # R(t-1) en la pose anterior
    Rt_1_est = getRotCancellationMatrix( odometry_array[2,0] ) # R(t-1) en la pose estimada x^ 
    
    
    odom_potential = (Rt_1 @ ( x_t - pose_array[:,1] )) - (Rt_1_est @ ( odometry_array[:,1] - odometry_array[:,0]))
             
    # odom_potential[2]= angleRectification(odom_potential[2])
    
    return odom_potential

@njit(cache=True)
def calcAngleVariationPotential(pose_array, x_t):
    
              #theta(t-1)  -  theta(t)
    arg= (pose_array[2,1]  -  x_t[2] )
    return    np.tan( arg   )**2

@njit(cache=True)
def calcAngleVariationJacobian(pose_array, x_t):
    vector = np.zeros(3)
    
              #theta(t-1)  -  theta(t)
    arg= (pose_array[2,1]  -  x_t[2] )
    
    vector[2] = 2 * np.tan(arg) * (1/(( np.cos(arg) )**2)) *(-1) 
    return vector 


@njit
def my_potentials_func(x_t, pose_memory, d_od_memory, in_od_memory, k_odo_1, k_odo_2, k_cont, k_angle):
    
    # x_t[2] = angleRectification(x_t[2]) 
    
    cp= calcContinuityPotential(pose_memory, x_t) #cont potential
        
    odo_pot_1 =  calcOdometryPotential(pose_memory, d_od_memory, x_t) #odometry potential 1
    
    
    odo_pot_2 =  calcOdometryPotential(pose_memory, in_od_memory, x_t) #odometry potential 2
    
    angle_pot = calcAngleVariationPotential(pose_memory, x_t)
    
    od_pot_1 = k_odo_1 * odo_pot_1.T @ odo_pot_1 
    od_pot_2 = k_odo_2 * odo_pot_2.T @ odo_pot_2 
    cont_pot = k_cont * cp.T @ cp
    ang_pot  = k_angle * angle_pot
    
    
    retval = od_pot_1 + od_pot_2  + cont_pot + ang_pot
    
    # print("odo 1:\t {}, odo 2:\t {}, cont:\t {} angle:\t {} retval:\t {}".format(od_pot_1, od_pot_2, cont_pot, ang_pot, retval))
    # print("x_t:\t {} odo 1:\t {:0.5f}, odo 2:\t {:0.5f}, cont:\t {:0.5f} angle:\t {:0.5f} retval:\t {:0.5f}".format(x_t, od_pot_1, od_pot_2, cont_pot, ang_pot,retval))
    # print("x_t:\t {} odo 1:\t {}, odo 2:\t {}, cont:\t {} angle:\t {} retval:\t {}".format(x_t, od_pot_1, od_pot_2, cont_pot, ang_pot,retval))
   
    return retval


# @njit 
def my_potentials_jac(x_t, pose_memory, d_od_memory, in_od_memory, k_odo_1, k_odo_2, k_cont, k_angle):
    """
    arrays have the following structure
    
    pose
    
    [x(t-2) x(t-1)]
    [y(t-2) y(t-1)]
    [theta(t-2) theta(t-1)]
    
    memoria de saltos odomérticos 
    [x(t-1) x(t)]
    [y(t-1) y(t)]
    [theta(t-1) theta(t)]
    
    
    x_t = [x(t)]
          [y(t)]
          [theta(t)]
     
    
    """
    Rt_1      =  getRotCancellationMatrix( pose_memory[2,1] )     # R(t-1) en la pose anterior
    
    odo_pot_1 =  calcOdometryPotential(pose_memory, d_od_memory, x_t) #odometry potential 1
    odo_pot_2 =  calcOdometryPotential(pose_memory, in_od_memory, x_t) #odometry potential 2
    cont_pot  =  calcContinuityPotential(pose_memory, x_t) #cont potential
       
    ang_jac   =    k_angle * calcAngleVariationJacobian(pose_memory, x_t)
    
    odo_jac_1 =  2*k_odo_1 * Rt_1.T @ odo_pot_1
    odo_jac_2 =  2*k_odo_2 * Rt_1.T @ odo_pot_2
    
    cont_jac  = -2*k_cont * Rt_1.T @ cont_pot
    
    
    
    
    retval = odo_jac_1 + odo_jac_2 + cont_jac + ang_jac
    
    # print("jac: ",retval)
    
    return retval


def getICMpose(x_0,pose_memory, d_od_memory, in_od_memory, k_odo_1, k_odo_2, k_cont, k_angle ):
    
    """
    arrays have the following structure
    
    pose
    
    [x(t-2) x(t-1)]
    [y(t-2) y(t-1)]
    [theta(t-2) theta(t-1)]
    
    memoria de saltos odomérticos 
    [x(t-1) x(t)]
    [y(t-1) y(t)]
    [theta(t-1) theta(t)]
    
    
    x_t = [x(t)]
          [y(t)]
          [theta(t)]
     
    
    """
 
    x = minimize(my_potentials_func,
                    x0 = x_0, 
                    args = (pose_memory, d_od_memory, in_od_memory, k_odo_1, k_odo_2, k_cont, k_angle),
                    method ='BFGS',
                    jac= my_potentials_jac,
                    tol= 1e-3,
                    options={'gtol': 1e-3,'disp': False}
                    )
   
    
    
    return x.x







"""
@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@      3D PART      @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
"""
@njit(cache=True)
def calcAngleVariationPotential3D(pose_array, x_t):
  
                      #ang(t-1)       -  ang(t)
    arg1 = pose_array[3,1]  -  x_t[3] 
    arg2 = pose_array[4,1]  -  x_t[4] 
    arg3 = pose_array[5,1]  -  x_t[5] 
    
    arg1= angleRectification(arg1)
    arg2= angleRectification(arg2)
    arg3= angleRectification(arg3)
    
    ang1_var= np.tan( arg1 )**2
    ang2_var= np.tan( arg2 )**2
    ang3_var= np.tan( arg3 )**2
    
    orig = ang1_var + ang2_var + ang3_var
    
    
    return    orig





@njit(cache=True)
def calcAngleVariationJacobian3D(pose_array, x_t):
    vector = np.zeros(6)
            #ang(t-1)       -  ang(t)
    arg1 = pose_array[3,1]  -  x_t[3] 
    arg2 = pose_array[4,1]  -  x_t[4] 
    arg3 = pose_array[5,1]  -  x_t[5] 
    
    vector[3] = 2 * np.tan(arg1) * (1/(( np.cos(arg1) )**2)) *(-1) 
    vector[4] = 2 * np.tan(arg2) * (1/(( np.cos(arg2) )**2)) *(-1) 
    vector[5] = 2 * np.tan(arg3) * (1/(( np.cos(arg3) )**2)) *(-1) 
    
    return vector 

@njit
def getRotMatrix3D(roll, pitch,yaw):
    
    # Rotación alrededor de X
    R_x = np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(roll), -np.sin(roll)],
        [0.0, np.sin(roll), np.cos(roll)]
    ],dtype=np.float64)
    
    # Rotación alrededor de Y
    R_y = np.array([
        [np.cos(pitch), 0.0, np.sin(pitch)],
        [0.0, 1.0, 0.0],
        [-np.sin(pitch), 0.0, np.cos(pitch)]
    ],dtype=np.float64)
    
    # Rotación alrededor de Z
    R_z = np.array([
        [np.cos(yaw), -np.sin(yaw), 0.0],
        [np.sin(yaw), np.cos(yaw), 0.0],
        [0.0, 0.0, 1.0]
    ])
    
    r_mat = R_z @ R_y @ R_x
    # r_mat = pytransform3d.rotations.check_matrix(r_mat)
    return r_mat

    
@njit
def getRotCancellationMatrix3D(roll, pitch,yaw):
   
    """
    roll  : angle associated with x axis 
    pitch : angle associated with y axis
    yaw   : angle associated with z axis
    """
    mat = np.zeros((6,6))
    
    mat[:3,:3] = (getRotMatrix3D(roll, pitch, yaw)).T
    mat[3,3]  = 1.0
    mat[4,4]  = 1.0
    mat[5,5]  = 1.0
    
    return mat
    

"""
si chilla usar banderitas
"""
@njit
def calcContinuityPotential3D_itN(prev_iter_pose_memory, corrected_pose_memory, x_t):
    """
    arrays have the following structure
    
    prev iter pose                      corrected pose 
    
    [x(t+1)      x(t+2)]                [x(t-2)      x(t-1)]
    [y(t+1)      y(t+2)]                [y(t-2)      y(t-1)]
    [z(t+1)      z(t+2)]                [z(t-2)      z(t-1)]
    [phi(t+1)    phi(t+2)]              [phi(t-2)    phi(t-1)]
    [theta(t+1)  theta(t+2)]            [theta(t-2)  theta(t-1)]
    [psi(t+1)    psi(t+2)]              [psi(t-2)    psi(t-1)]
    """
    
    arg1 = np.zeros(6)
    arg2 = np.zeros(6)
    arg3 = np.zeros(6)
    arg4 = np.zeros(6)
    
    Rt_2  = getRotCancellationMatrix3D(corrected_pose_memory[3,0], corrected_pose_memory[4,0], corrected_pose_memory[5,0]) # R(t-2)
    Rt_1  = getRotCancellationMatrix3D(corrected_pose_memory[3,1], corrected_pose_memory[4,1], corrected_pose_memory[5,1]) # R(t-1)
    Rt    = getRotCancellationMatrix3D(x_t[3], x_t[4], x_t[5]) # R(t)
        
    
    arg1 = Rt_2 @ (corrected_pose_memory[:,1] - corrected_pose_memory[:,0])  #R(t-2) (x(t-1) - x(t-2)) ]
    
    arg2 = Rt_1 @ (x_t - corrected_pose_memory[:,1]) #R(t-1) (x(t) - x(t-1))
    
    if not np.all(prev_iter_pose_memory[:,0] ==0 ): 
        Rt_p1 = getRotCancellationMatrix3D(prev_iter_pose_memory[3,0], prev_iter_pose_memory[4,0], prev_iter_pose_memory[5,0]) # R(t+1)
        arg3 = Rt   @ (prev_iter_pose_memory[:,0] - x_t) #R(t) (x(t+1) - x(t))
    else:
        a=1
        
        if not np.all(prev_iter_pose_memory[:,1] == 0 ): 
            arg4 = Rt_p1   @ (prev_iter_pose_memory[:,1] - prev_iter_pose_memory[:,0]) #R(t+1) (x(t+2) - x(t+1))
        else:
            a=1
        
    
    
    
    # [R(t-2) (x(t-1) - x(t-2)) ] - [R(t-1) (x(t) - x(t-1)) ]
    r1 = arg1 - arg2
    
    # [ R(t-1) (x(t) - x(t-1)) ] - [ R(t) (x(t+1) - x(t)) ]
    r2 = arg2 - arg3
    
    # [ R(t) (x(t+1) - x(t)) ] - [ R(t+1) (x(t+2) - x(t+1)) ]
    r3 = arg3 - arg4
    
    
    r1[3]= angleRectification(r1[3])
    r1[4]= angleRectification(r1[4])
    r1[5]= angleRectification(r1[5])
    
    r2[3]= angleRectification(r2[3])
    r2[4]= angleRectification(r2[4])
    r2[5]= angleRectification(r2[5])
    
    r3[3]= angleRectification(r3[3])
    r3[4]= angleRectification(r3[4])
    r3[5]= angleRectification(r3[5])
    
    
    return r1,r2,r3


@njit
def calcOdometryPotential3D_itN(prev_iter_pose_memory, corrected_pose_memory, odometry_memory, x_t):
    """
    arrays have the following structure
    
    prev iter pose                      corrected pose 
    
    [x(t+1)      x(t+2)]                [x(t-2)      x(t-1)]
    [y(t+1)      y(t+2)]                [y(t-2)      y(t-1)]
    [z(t+1)      z(t+2)]                [z(t-2)      z(t-1)]
    [phi(t+1)    phi(t+2)]              [phi(t-2)    phi(t-1)]
    [theta(t+1)  theta(t+2)]            [theta(t-2)  theta(t-1)]
    [psi(t+1)    psi(t+2)]              [psi(t-2)    psi(t-1)]
    
       
    memoria de saltos odométricos 
    
    [x(t-1)      x(t)       x(t+1)     x(t+2)]
    [y(t-1)      y(t)       y(t+1)     y(t+2)]
    [z(t-1)      z(t)       z(t+1)     z(t+2)]
    [phi(t-1)    phi(t)     phi(t+1)   phi(t+2)]
    [theta(t-1)  theta(t)   theta(t+1) theta(t+2)]
    [psi(t-1)    psi(t)     psi(t+1)   psi(t+2)]
    
    x_t = [ x(t)    ]
          [ y(t)    ]
          [ z(t)    ]
          [ phi(t)  ] 
          [ theta(t)]
          [ psi(t)  ] 
    """
    
    
    Rt_1  = getRotCancellationMatrix3D(corrected_pose_memory[3,1], corrected_pose_memory[4,1], corrected_pose_memory[5,1]) # R(t-1)
    Rt    = getRotCancellationMatrix3D(x_t[3], x_t[4], x_t[5])
    Rt_1_est  = getRotCancellationMatrix3D(odometry_memory[3,0], odometry_memory[4,0], odometry_memory[5,0]) # R(t-1)^
    Rt_est    = getRotCancellationMatrix3D(odometry_memory[3,1], odometry_memory[4,1], odometry_memory[5,1]) # R(t)^
    
    arg1 = Rt_1     @ (x_t - corrected_pose_memory[:,1])            # R(t-1) (x(t) - x(t-1))
    arg2 = Rt_1_est @ (odometry_memory[:,1] - odometry_memory[:,0]) # R^(t-1) (x^(t) - x^(t-1))
    
    # [ (R(t-1) (x(t) - x(t-1))) - (R(t-1)^ (x^(t) - x^(t-1)))  ]
    r1 = arg1 - arg2
    r1[3]= angleRectification(r1[3])
    r1[4]= angleRectification(r1[4])
    r1[5]= angleRectification(r1[5])
    
    if not np.all(prev_iter_pose_memory[:,0] ==0 ): 
        arg3 = Rt       @ ( prev_iter_pose_memory[:,0] - x_t)            # R(t) (x(t+1) - x(t))
        arg4 = Rt_est   @ ( odometry_memory[:,2] - odometry_memory[:,1]) # R^(t) (x^(t+1) - x^(t))
        
        # [ (R(t) (x(t+1) - x(t))) - (R^(t) (x^(t+1) - x^(t))) ]
        r2 = arg3 - arg4
        
        r2[3]= angleRectification(r2[3])
        r2[4]= angleRectification(r2[4])
        r2[5]= angleRectification(r2[5])
    else: #se aplica cero cuando no hay mediciones hacia adelante
        r2 = np.zeros(6)
    
    return r1, r2

@njit
def calcZPotential3D_itN(prev_iter_pose_memory, corrected_pose_memory, x_t):
    """
    arrays have the following structure
    
    prev iter pose                      corrected pose 
    
    [x(t+1)      x(t+2)]                [x(t-2)      x(t-1)]
    [y(t+1)      y(t+2)]                [y(t-2)      y(t-1)]
    [z(t+1)      z(t+2)]                [z(t-2)      z(t-1)]
    [phi(t+1)    phi(t+2)]              [phi(t-2)    phi(t-1)]
    [theta(t+1)  theta(t+2)]            [theta(t-2)  theta(t-1)]
    [psi(t+1)    psi(t+2)]              [psi(t-2)    psi(t-1)]
    
    """
    return  (CAM_HEIGHT - corrected_pose_memory[1,2])**2 + (CAM_HEIGHT - x_t[2])**2 + (CAM_HEIGHT - prev_iter_pose_memory[0,2])**2


@njit
def my_potentials_func3D_itN(x_t, prev_iter_pose_memory, corrected_pose_memory, odometry_1_memory, odometry_2_memory, k_odo_1, k_odo_2, k_cont, k_height):
    
    cp_r1,cp_r2,cp_r3        = calcContinuityPotential3D_itN(prev_iter_pose_memory, corrected_pose_memory, x_t) #cont potential
        
    r1_odo1, r2_odo1 =  calcOdometryPotential3D_itN(prev_iter_pose_memory, corrected_pose_memory, odometry_1_memory, x_t) #odometry potential 1
    r1_odo2, r2_odo2 =  calcOdometryPotential3D_itN(prev_iter_pose_memory, corrected_pose_memory, odometry_2_memory, x_t) #odometry potential 2
    
    cont_pot = k_cont * ( (cp_r1.T @ cp_r1) + (cp_r2.T @ cp_r2) + (cp_r3.T @ cp_r3) )
    
    od_pot_1 = k_odo_1 * ( ( r1_odo1.T @ r1_odo1 ) + ( r2_odo1.T @ r2_odo1 ) )
    od_pot_2 = k_odo_2 * ( ( r1_odo2.T @ r1_odo2 ) + ( r2_odo2.T @ r2_odo2 ) )
    
    z_pot    = k_height * calcZPotential3D_itN(prev_iter_pose_memory, corrected_pose_memory, x_t)
    
    
    retval = od_pot_1 + od_pot_2 + cont_pot + z_pot
    
    # print("odo 1:\t {}, odo 2:\t {}, cont:\t {} retval:\t {}".format(od_pot_1, od_pot_2, cont_pot, retval))
    # retval = cont_pot
    return retval       



def getICMpose3D_nthIt(x_0,
                       prev_iter_pose_memory,
                       corrected_pose_memory,
                       odometry_1_memory,   
                       odometry_2_memory,
                       k_odo_1, k_odo_2, k_cont, k_height):

    """
    arrays have the following structure
    
    prev iter pose                      corrected pose 
    
    [x(t+1)      x(t+2)]                [x(t-2)      x(t-1)]
    [y(t+1)      y(t+2)]                [y(t-2)      y(t-1)]
    [z(t+1)      z(t+2)]                [z(t-2)      z(t-1)]
    [phi(t+1)    phi(t+2)]              [phi(t-2)    phi(t-1)]
    [theta(t+1)  theta(t+2)]            [theta(t-2)  theta(t-1)]
    [psi(t+1)    psi(t+2)]              [psi(t-2)    psi(t-1)]
    
       
    memoria de saltos odométricos 
    
    [x(t-1)      x(t)       x(t+1)     x(t+2)]
    [y(t-1)      y(t)       y(t+1)     y(t+2)]
    [z(t-1)      z(t)       z(t+1)     z(t+2)]
    [phi(t-1)    phi(t)     phi(t+1)   phi(t+2)]
    [theta(t-1)  theta(t)   theta(t+1) theta(t+2)]
    [psi(t-1)    psi(t)     psi(t+1)   psi(t+2)]
    
    x_t = [ x(t)    ]
          [ y(t)    ]
          [ z(t)    ]
          [ phi(t)  ] 
          [ theta(t)]
          [ psi(t)  ] 
    """
    x = minimize(my_potentials_func3D_itN,
                    x0 = x_0, 
                    args = (prev_iter_pose_memory, corrected_pose_memory, odometry_1_memory, odometry_2_memory, k_odo_1, k_odo_2, k_cont, k_height),
                    method ='BFGS',
                    tol= 1e-3,
                    options={'gtol': 1e-3,'disp': False}
                    )
   
    
    # print("x_0: {},{},{},{},{},{}".format( x_0[0], x_0[1], x_0[2], x_0[3], x_0[4], x_0[5]))
    # print("x_f: {},{},{},{},{},{}".format( x.x[0], x.x[1], x.x[2], x.x[3], x.x[4], x.x[5]))
    return x.x  




# Definir un umbral de distancia para eliminar outliers EN LAS NUBES DE PUNTOS
DISTANCE_THRESHOLD = 0.06 # m, es decor 0.06 = 6cm

CAM_HEIGHT = 0.3 # 0.4 = 40 cm
SCALE_CONSTANT_OBS = 0.01 #0.01

class PointCloudFIFO:
    def __init__(self, max_size=10):
        """
        Inicializa la memoria FIFO para nubes de puntos.
        
        :param max_size: Número máximo de nubes de puntos a almacenar.
        """
        self.max_size = max_size
        self.clouds = deque(maxlen=max_size)  # Estructura FIFO con límite de tamaño
    
    def add_point_cloud(self, point_cloud):
        """
        Agrega una nueva nube de puntos al almacenamiento FIFO.
        
        :param point_cloud: Nube de puntos como un arreglo NumPy de tamaño (n, 3).
        """
        if point_cloud.shape[1] != 3:
            raise ValueError("La nube de puntos debe tener un tamaño (n, 3).")
        self.clouds.append(point_cloud)
    
    def get_all_clouds(self):
        """
        Retorna todas las nubes de puntos almacenadas como un único arreglo NumPy.
        
        :return: Arreglo NumPy de tamaño (X, 3), donde X es el total de puntos acumulados.
        """
        if not self.clouds:
            return np.empty((0, 3))  # Retorna un arreglo vacío si no hay nubes almacenadas
        return np.vstack(self.clouds)


def cam2World(pointCloud, transform):
    
    ctW= np.array([[1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0]])
   
    t = transform[:3]
    R = getRotMatrix3D(transform[3],transform[4],transform[5])
    
    
    
    R_W  = ctW @ R @ ctW.T #ctW cam to world
    t_W  = ctW @ t
    
    f_pcloud = pointCloud[pointCloud[:, 2] < 5] #filter far away points
  
    pcloud_W = f_pcloud @ R_W.T + t_W
    
    retval = np.zeros(pcloud_W.shape)
    
    # retval = pcloud_W[pcloud_W[:, 2] < 3]
    
    retval[:,0] = pcloud_W[:,0]
    retval[:,1] = pcloud_W[:,2]
    retval[:,2] = -pcloud_W[:,1]
        
    return retval

 
def find_correspondences_and_filter_outliers(points1, points2, distance_threshold, search_tree):
    
    """
    Encuentra correspondencias entre dos nubes de puntos y elimina outliers basados en un umbral de distancia.

    Args:
        points1: Numpy array de tamaño (n, 3) o (n, 2) con los puntos de la nube 1.
        points2: Numpy array de tamaño (m, 3) o (m, 2) con los puntos de la nube 2.
        distance_threshold: Distancia máxima permitida para considerar una correspondencia válida.

    Returns:
        filtered_points1: Puntos de la nube 1 después de eliminar outliers.
        filtered_points2: Puntos correspondientes en la nube 2.
    """
    
    # Encontrar el vecino más cercano para cada punto de la nube 1
    # por defecto la distancia es la distancia euclídea
    query_distances, indices = search_tree.query(points2)
    
    # print("Distancias calculadas:", query_distances)
    # Filtrar correspondencias basadas en el umbral de distancia
    valid_mask = query_distances < distance_threshold
    filtered_points2 = points2[valid_mask]
    filtered_points1 = points1[indices[valid_mask]]
    
    # plot_point_clouds(points1, points2, filtered_points1, filtered_points2)
    
    
    return filtered_points1, filtered_points2, query_distances[valid_mask]

def calcObservationsPotential3D_itN(map_t_1, map_t, curr_pcloud, next_pcloud, s_tree, x_t):
    # stree está hecho con el mapa hasta t-1, sirve para el primer termino del potencial
    error_1=0
    error_2=0
    
    ###
    # TRABAJO CON EL PRIMER TÉRMINO (incluye t y t+1)
    ###
    
    curr_pcloud_W = cam2World(curr_pcloud, x_t)
    
    # Encontrar correspondencias y filtrar outliers
    _, _, distances = find_correspondences_and_filter_outliers(map_t_1, curr_pcloud_W, DISTANCE_THRESHOLD, s_tree)
    
    N = len(distances)
    
    if N<20:
        error_1=10
    else:
        error_1 = np.mean(distances**2)
    
    ###
    # TRABAJO CON EL SEGUNDO TÉRMINO (incluye t y t+1)
    ###
    #agrego los puntos actuales transformados al mapa local
    aux_map = np.vstack((map_t, curr_pcloud_W))
    second_tree = KDTree(aux_map)
    
    next_pcloud_W = cam2World(next_pcloud, x_t)
    
    # Encontrar correspondencias y filtrar outliers
    _, _, distances2 = find_correspondences_and_filter_outliers(aux_map, next_pcloud_W, DISTANCE_THRESHOLD, second_tree)
    
    N2 = len(distances2)
    
    if N2<20:
        error_2=10
    else:
        error_2 = np.mean(distances2**2)
        
    
    
    return  error_1 + error_2










def my_potentials_func3D_itN_w_obs(x_t, prev_iter_pose_memory, corrected_pose_memory, odometry_1_memory, odometry_2_memory, map_t_1, map_t, curr_Pcloud, next_Pcloud, s_tree, k_odo_1, k_odo_2, k_cont, k_obs, k_height):
    
    cp_r1, cp_r2, cp_r3 = calcContinuityPotential3D_itN(prev_iter_pose_memory, corrected_pose_memory, x_t) #cont potential
        
    r1_odo1, r2_odo1 =  calcOdometryPotential3D_itN(prev_iter_pose_memory, corrected_pose_memory, odometry_1_memory, x_t) #odometry potential 1
    r1_odo2, r2_odo2 =  calcOdometryPotential3D_itN(prev_iter_pose_memory, corrected_pose_memory, odometry_2_memory, x_t) #odometry potential 2
    
    cont_pot = k_cont   * ( (cp_r1.T @ cp_r1) + (cp_r2.T @ cp_r2) + (cp_r3.T @ cp_r3) )
    
    od_pot_1 = k_odo_1  * ( ( r1_odo1.T @ r1_odo1 ) + ( r2_odo1.T @ r2_odo1 ) )
    od_pot_2 = k_odo_2  * ( ( r1_odo2.T @ r1_odo2 ) + ( r2_odo2.T @ r2_odo2 ) )
    
    z_pot    = k_height * calcZPotential3D_itN(prev_iter_pose_memory, corrected_pose_memory, x_t)
    
    obs_pot = k_obs * calcObservationsPotential3D_itN(map_t_1, map_t, curr_Pcloud, next_Pcloud, s_tree, x_t) * SCALE_CONSTANT_OBS

    
    
    retval = od_pot_1 + od_pot_2 + cont_pot + z_pot + obs_pot
    
    # print("odo 1:\t {}, odo 2:\t {}, cont:\t {} retval:\t {}".format(od_pot_1, od_pot_2, cont_pot, retval))
    # retval = cont_pot
    return retval   


def getICMpose3D_nthIt_w_obs(x_0,
                       prev_iter_pose_memory,
                       corrected_pose_memory,
                       odometry_1_memory,   
                       odometry_2_memory,
                       map_t_1,  # mapa en el tiempo (t-1)
                       map_t,    # mapa en (t-1) para agregarle las observaciones transformadas
                       curr_PointCloud,
                       next_PointCloud,
                       k_odo_1, k_odo_2, k_cont, k_obs, k_height):

    """
    arrays have the following structure
    
    prev iter pose                      corrected pose 
    
    [x(t+1)      x(t+2)]                [x(t-2)      x(t-1)]
    [y(t+1)      y(t+2)]                [y(t-2)      y(t-1)]
    [z(t+1)      z(t+2)]                [z(t-2)      z(t-1)]
    [phi(t+1)    phi(t+2)]              [phi(t-2)    phi(t-1)]
    [theta(t+1)  theta(t+2)]            [theta(t-2)  theta(t-1)]
    [psi(t+1)    psi(t+2)]              [psi(t-2)    psi(t-1)]
    
       
    memoria de saltos odométricos 
    
    [x(t-1)      x(t)       x(t+1)     x(t+2)]
    [y(t-1)      y(t)       y(t+1)     y(t+2)]
    [z(t-1)      z(t)       z(t+1)     z(t+2)]
    [phi(t-1)    phi(t)     phi(t+1)   phi(t+2)]
    [theta(t-1)  theta(t)   theta(t+1) theta(t+2)]
    [psi(t-1)    psi(t)     psi(t+1)   psi(t+2)]
    
    x_t = [ x(t)    ]
          [ y(t)    ]
          [ z(t)    ]
          [ phi(t)  ] 
          [ theta(t)]
          [ psi(t)  ] 
    """
    if (np.all(map_t_1.ndim < 2)) or (np.all(map_t.ndim < 2)): #no hay mapa, es la 1er iteracion
    
        x = minimize(my_potentials_func3D_itN,
                        x0 = x_0, 
                        args = (prev_iter_pose_memory, corrected_pose_memory, odometry_1_memory, odometry_2_memory, k_odo_1, k_odo_2, k_cont, k_height),
                        method ='BFGS',
                        tol= 1e-3,
                        options={'gtol': 1e-3,'disp': False}
                        )
        
    else:
        search_tree = KDTree(map_t_1)
        
        x = minimize(my_potentials_func3D_itN_w_obs,
                            x0 = x_0,                                    
                            args = (prev_iter_pose_memory, corrected_pose_memory, odometry_1_memory, odometry_2_memory, map_t_1, map_t, curr_PointCloud, next_PointCloud, search_tree , k_odo_1, k_odo_2, k_cont, k_obs, k_height),
                            method ='BFGS',
                            tol= 1e-3,
                            options={'gtol': 1e-3,'disp': False}
                            )
   
    
    # print("x_0: {},{},{},{},{},{}".format( x_0[0], x_0[1], x_0[2], x_0[3], x_0[4], x_0[5]))
    # print("x_f: {},{},{},{},{},{}".format( x.x[0], x.x[1], x.x[2], x.x[3], x.x[4], x.x[5]))
    return x.x  


def mat2vectPose(matrixPose):
    # convention ='xyz'
    dd=Rota.from_matrix(matrixPose[:3, :3])
    theta_x, theta_y, theta_z   = dd.as_euler('xyz')
        
    vectorPose = np.array([matrixPose[0,3],
                    matrixPose[1,3],
                    matrixPose[2,3], 
                    theta_x,
                    theta_y,
                    theta_z])  #direct accumulated pose measurement x
    return vectorPose


def plotICMTrajectory(traj1,traj2,traj3,iteration_number):
   
    fig_title = "Estimacion ICM iteración " + str(iteration_number)
    poses1   = np.array(traj1)
    legend1 = "Estimación del sist. Directo"

    poses2   = np.array(traj2)
    legend2 = "Estimación del sist. Indirecto RANSAC"

    poses3   = np.array(traj3)
    legend3 = "Estimacion ICM iteración " + str(iteration_number)

    x1_world = poses1[:, 0, 3]
    y1_world = poses1[:, 1, 3]
    z1_world = poses1[:, 2, 3] 

    x2_world = poses2[:, 0, 3]
    y2_world = poses2[:, 1, 3]
    z2_world = poses2[:, 2, 3] 

    x3_world = poses3[:, 0, 3]
    y3_world = poses3[:, 1, 3]
    z3_world = poses3[:, 2, 3] 


    # # Ploteo de la trayectoria 2D
    # fig = plt.figure()

    # ax = fig.add_subplot(111)
    # ax.set_title(fig_title)
    # ax.plot(x1_world, y1_world, label=legend1, color='red')
    # # ax.scatter(x1_world, y1_world, color='red')

    # ax.plot(x2_world, y2_world, label=legend2, color='green')
    # # ax.scatter(x2_world, y2_world, color='red')

    # ax.plot(x3_world, y3_world, label=legend3, color='blue')
    # # ax.scatter(x3_world, y3_world, color='red')



    # # Etiquetas de los ejes
    # ax.set_xlabel('Eje X')
    # ax.set_ylabel('Eje Y')

    # # Put a legend to the right of the current axis
    # ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    # ax.set_aspect('equal', 'box')

    # plt.show()
    # plt.grid()
    
    # Ploteo de la trayectoria 3D
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title(fig_title)
    # Plotear la trayectoria de la cámara 2d
    ax.plot(x3_world, y3_world, z3_world, label='Trayectoria de la cámara 3D', color='blue')

    # Plotear las poses individuales (opcional)
    ax.scatter(x3_world, y3_world, z3_world, color='red')

    # Etiquetas de los ejes
    ax.set_xlabel('Eje X')
    ax.set_ylabel('Eje Y')
    ax.set_zlabel('Eje Z')
    

    # Configurar el aspecto de la gráfica
    # ax.view_init(elev=-180, azim=0)
    ax.legend()
    plt.show()
    plt.grid()
    
    return

def plotICMSeparateEstimations(x0_hist, xf_hist, iteration_number):
   
    
    fig_title = "Estimaciones particulares iteración " + str(iteration_number)
    
    fig, axs = plt.subplots(6)
    # plt.title(fig_title)
    x_0_hist = np.array(x0_hist)
    x_f_hist = np.array(xf_hist)
        
    axs[0].plot(x_0_hist[:,0],'r')
    axs[0].plot(x_f_hist[:,0],'b')
    axs[0].set_title(fig_title)
    axs[0].set_ylabel("x")
    axs[0].grid()

    axs[1].plot(x_0_hist[:,1],'r')
    axs[1].plot(x_f_hist[:,1],'b')
    axs[1].set_ylabel("y")
    axs[1].grid()

    axs[2].plot(x_0_hist[:,2],'r')
    axs[2].plot(x_f_hist[:,2],'b')
    axs[2].set_ylabel("z")
    axs[2].grid()

    axs[3].plot(x_0_hist[:,3],'r')
    axs[3].plot(x_f_hist[:,3],'b')
    axs[3].set_ylabel("x_angle")
    axs[3].grid()

    axs[4].plot(x_0_hist[:,4],'r')
    axs[4].plot(x_f_hist[:,4],'b')
    axs[4].set_ylabel("y_angle")
    axs[4].grid()

    axs[5].plot(x_0_hist[:,5],'r')
    axs[5].plot(x_f_hist[:,5],'b')
    axs[5].set_ylabel("z_angle")
    axs[5].grid()
    return

def runNiterations(odometry_1_pose_hist, odometry_2_pose_hist, icm_it_0_pose_hist, n_iterations):
    """
    arrays have the following structure
    
    prev iter pose                      corrected pose 
    
    [x(t+1)      x(t+2)]                [x(t-2)      x(t-1)]
    [y(t+1)      y(t+2)]                [y(t-2)      y(t-1)]
    [z(t+1)      z(t+2)]                [z(t-2)      z(t-1)]
    [phi(t+1)    phi(t+2)]              [phi(t-2)    phi(t-1)]
    [theta(t+1)  theta(t+2)]            [theta(t-2)  theta(t-1)]
    [psi(t+1)    psi(t+2)]              [psi(t-2)    psi(t-1)]
    
       
    memoria de saltos odométricos 
    
    [x(t-1)      x(t)       x(t+1)     x(t+2)]
    [y(t-1)      y(t)       y(t+1)     y(t+2)]
    [z(t-1)      z(t)       z(t+1)     z(t+2)]
    [phi(t-1)    phi(t)     phi(t+1)   phi(t+2)]
    [theta(t-1)  theta(t)   theta(t+1) theta(t+2)]
    [psi(t-1)    psi(t)     psi(t+1)   psi(t+2)]
    
    x_t = [ x(t)    ]
          [ y(t)    ]
          [ z(t)    ]
          [ phi(t)  ] 
          [ theta(t)]
          [ psi(t)  ] 
    """
    
    # odometry_1_memory_nth_it= np.zeros((6,4)) #guarda los saltos odometricos directos desde t-1 hasta t
    # odometry_2_memory_nth_it= np.zeros((6,4)) #guarda los saltos odometricos indirectos desde t-1 hasta t
    # prev_iter_pose_memory_nth_it = np.zeros((6,2))
    # corrected_pose_memory_nth_it = np.zeros((6,2))
    
    revolutions = len(odometry_1_pose_hist) 
    
    itN_k_odo_1   = 1
    itN_k_odo_2 = 1
    itN_k_cont =1
    itN_k_height =0
    
    
    plotICMTrajectory(odometry_1_pose_hist, odometry_2_pose_hist, icm_it_0_pose_hist,0)
    
    plt.pause(1)
    
    poses_itN = [] #almacena las poses obtenidas para ploteo
    # Como la funcion para insertar mediciones desplaza hacia la izquierda, antes de empezar a iterar con x(t), necesito cargarle al sistema las mediciones "futuras".
    # A medida que el algoritmo avanza, voy insertando nuevas mediciones y las viejas van quedando hacia la izquierda en las posiciones que se necesita
    for iters in range(n_iterations):
        
        
        
        if iters == 0:
            icm_it_n_pose_hist = icm_it_0_pose_hist
        else:
            icm_it_n_pose_hist = poses_itN
            print("poses_itN tiene: ", len(poses_itN))
        
        odometry_1_memory_nth_it= np.zeros((6,4)) #guarda los saltos odometricos directos desde t-1 hasta t+2
        odometry_2_memory_nth_it= np.zeros((6,4)) #guarda los saltos odometricos indirectos desde t-1 hasta t+2
        prev_iter_pose_memory_nth_it = np.zeros((6,2))
        corrected_pose_memory_nth_it = np.zeros((6,2))
        poses_itN = [] #almacena las poses obtenidas para ploteo
        x_0_hist  = []
        x_f_hist  = []
        
        for j in range(revolutions + 2):
            print("iter: {}, frame: {}/{}".format(iters+1 , j ,len(icm_it_n_pose_hist) ))
            
            
            if j<2:     # inicializo para llenar los lugares (t+1) y (t+2) 
            
                od1_m = odometry_1_pose_hist[j]
                od2_m = odometry_2_pose_hist[j]
                icm_it_0_m = icm_it_n_pose_hist[j]
                
                od1_v = mat2vectPose(od1_m)
                od2_v = mat2vectPose(od2_m) 
                icm_it_0_v = mat2vectPose(icm_it_0_m) 
            
                prev_iter_pose_memory_nth_it  = insert_measurement(prev_iter_pose_memory_nth_it , icm_it_0_v) 
                odometry_1_memory_nth_it   = insert_measurement(odometry_1_memory_nth_it , od1_v)
                odometry_2_memory_nth_it   = insert_measurement(odometry_2_memory_nth_it , od2_v)
                
                
                
            
            elif j >= (revolutions): # Para que procese las ultimas dos poses es necesario poner en los tiempos futuros valores 0
                
                # NO DEBO LEER NADA PORQUE SE PASARÍA EL ÍNDICE
                x0 = prev_iter_pose_memory_nth_it[:,0]
                
                prev_iter_pose_memory_nth_it  = insert_measurement(prev_iter_pose_memory_nth_it , np.zeros(6)) 
                odometry_1_memory_nth_it   = insert_measurement(odometry_1_memory_nth_it , np.zeros(6))
                odometry_2_memory_nth_it   = insert_measurement(odometry_2_memory_nth_it , np.zeros(6))
                
                
                
                #estimo con icm
                icm_nth_it_pose = getICMpose3D_nthIt(x0, 
                                                     prev_iter_pose_memory_nth_it,
                                                     corrected_pose_memory_nth_it,
                                                     odometry_1_memory_nth_it,   
                                                     odometry_2_memory_nth_it,
                                                     itN_k_odo_1, itN_k_odo_2, itN_k_cont, itN_k_height)
                
                
                #guardo pose corregida
                corrected_pose_memory_nth_it   = insert_measurement(corrected_pose_memory_nth_it , icm_nth_it_pose)
                x_0_hist.append(x0)
                x_f_hist.append(icm_nth_it_pose)
                
                T_icm_nth_it = np.zeros((4,4))
                #Translation (esta forma de guardarlo se debe a la función de ploteo)
                T_icm_nth_it[0,3] = icm_nth_it_pose[0]
                T_icm_nth_it[1,3] = icm_nth_it_pose[1]
                T_icm_nth_it[2,3] = icm_nth_it_pose[2]
                T_icm_nth_it[3,3] = 1
                
                T_icm_nth_it[:3,:3] = icm.getRotMatrix3D(icm_nth_it_pose[3],
                                                         icm_nth_it_pose[4],
                                                         icm_nth_it_pose[5])
                poses_itN.append(T_icm_nth_it)
                
                
            else: #ingreso mediciones y estimo con icm normalmente
                od1_m = odometry_1_pose_hist[j]
                od2_m = odometry_2_pose_hist[j]
                icm_it_0_m = icm_it_n_pose_hist[j]
                
                od1_v = mat2vectPose(od1_m)
                od2_v = mat2vectPose(od2_m) 
                icm_it_0_v = mat2vectPose(icm_it_0_m) 
                
                # antes que lo desplace con un valor nuevo,
                # el valor que está en (t+1) pasa a ser (t)
                x0 = prev_iter_pose_memory_nth_it[:,0]
                prev_iter_pose_memory_nth_it  = insert_measurement(prev_iter_pose_memory_nth_it , icm_it_0_v) 
                odometry_1_memory_nth_it   = insert_measurement(odometry_1_memory_nth_it , od1_v)
                odometry_2_memory_nth_it   = insert_measurement(odometry_2_memory_nth_it , od2_v)
                
                #estimo con icm
                icm_nth_it_pose = getICMpose3D_nthIt(x0, 
                                                     prev_iter_pose_memory_nth_it,
                                                     corrected_pose_memory_nth_it,
                                                     odometry_1_memory_nth_it,   
                                                     odometry_2_memory_nth_it,
                                                     itN_k_odo_1, itN_k_odo_2, itN_k_cont, itN_k_height)
                
                #guardo pose corregida
                corrected_pose_memory_nth_it   = insert_measurement(corrected_pose_memory_nth_it , icm_nth_it_pose)
                
                x_0_hist.append(x0)
                x_f_hist.append(icm_nth_it_pose)
                
                T_icm_nth_it = np.zeros((4,4))
                #Translation (esta forma de guardarlo se debe a la función de ploteo)
                T_icm_nth_it[0,3] = icm_nth_it_pose[0]
                T_icm_nth_it[1,3] = icm_nth_it_pose[1]
                T_icm_nth_it[2,3] = icm_nth_it_pose[2]
                T_icm_nth_it[3,3] = 1
                
                T_icm_nth_it[:3,:3] = icm.getRotMatrix3D(icm_nth_it_pose[3],
                                                         icm_nth_it_pose[4],
                                                         icm_nth_it_pose[5])
                poses_itN.append(T_icm_nth_it)
                
    plotICMTrajectory(odometry_1_pose_hist, odometry_2_pose_hist, poses_itN, iters+1)
    # plotICMSeparateEstimations(x_0_hist, x_f_hist, iters+1)
    plt.pause(1)
        
    return 1


def runNiterations_w_obs(odometry_1_pose_hist, odometry_2_pose_hist, icm_it_0_pose_hist, obs_hist, n_iterations):
    """
    arrays have the following structure
    
    prev iter pose                      corrected pose 
    
    [x(t+1)      x(t+2)]                [x(t-2)      x(t-1)]
    [y(t+1)      y(t+2)]                [y(t-2)      y(t-1)]
    [z(t+1)      z(t+2)]                [z(t-2)      z(t-1)]
    [phi(t+1)    phi(t+2)]              [phi(t-2)    phi(t-1)]
    [theta(t+1)  theta(t+2)]            [theta(t-2)  theta(t-1)]
    [psi(t+1)    psi(t+2)]              [psi(t-2)    psi(t-1)]
    
       
    memoria de saltos odométricos 
    
    [x(t-1)      x(t)       x(t+1)     x(t+2)]
    [y(t-1)      y(t)       y(t+1)     y(t+2)]
    [z(t-1)      z(t)       z(t+1)     z(t+2)]
    [phi(t-1)    phi(t)     phi(t+1)   phi(t+2)]
    [theta(t-1)  theta(t)   theta(t+1) theta(t+2)]
    [psi(t-1)    psi(t)     psi(t+1)   psi(t+2)]
    
    x_t = [ x(t)    ]
          [ y(t)    ]
          [ z(t)    ]
          [ phi(t)  ] 
          [ theta(t)]
          [ psi(t)  ] 
    """
    local_map_fifo   = PointCloudFIFO(max_size=5)
    local_map_fifo_2 = PointCloudFIFO(max_size=4) # este mapa tiene uno menos a propósito porque lo que quiero es agregarle los puntos roto trasladados en el tiempo t para la optimizacion del potencial de observaciones
    
    
    # odometry_1_memory_nth_it= np.zeros((6,4)) #guarda los saltos odometricos directos desde t-1 hasta t
    # odometry_2_memory_nth_it= np.zeros((6,4)) #guarda los saltos odometricos indirectos desde t-1 hasta t
    # prev_iter_pose_memory_nth_it = np.zeros((6,2))
    # corrected_pose_memory_nth_it = np.zeros((6,2))
    
    revolutions = len(odometry_1_pose_hist) 
    
    itN_k_odo_1   = 1
    itN_k_odo_2 = 1
    itN_k_cont =1
    itN_k_obs =1
    itN_k_height =0
    
    
    plotICMTrajectory(odometry_1_pose_hist, odometry_2_pose_hist, icm_it_0_pose_hist,0)
    
    plt.pause(1)
    
    poses_itN = [] #almacena las poses obtenidas para ploteo
    
    # Como la funcion para insertar mediciones desplaza hacia la izquierda, antes de empezar a iterar con x(t), necesito cargarle al sistema las mediciones "futuras".
    # A medida que el algoritmo avanza, voy insertando nuevas mediciones y las viejas van quedando hacia la izquierda en las posiciones que se necesita
    for iters in range(n_iterations):
        
        
        
        if iters == 0:
            icm_it_n_pose_hist = icm_it_0_pose_hist
            
        else:
            icm_it_n_pose_hist = poses_itN
            
            print("poses_itN tiene: ", len(poses_itN))
        
        odometry_1_memory_nth_it= np.zeros((6,4)) #guarda los saltos odometricos directos desde t-1 hasta t+2
        odometry_2_memory_nth_it= np.zeros((6,4)) #guarda los saltos odometricos indirectos desde t-1 hasta t+2
        prev_iter_pose_memory_nth_it = np.zeros((6,2))
        corrected_pose_memory_nth_it = np.zeros((6,2))
        poses_itN = [] #almacena las poses obtenidas para ploteo
        x_0_hist  = []
        x_f_hist  = []
        
        
        for j in range(revolutions + 1):
            print("iter: {}, frame: {}/{}".format(iters, j ,len(icm_it_n_pose_hist) ))
            
            
            if j<2:     # inicializo para llenar los lugares (t+1) y (t+2) 
            
                od1_m = odometry_1_pose_hist[j]
                od2_m = odometry_2_pose_hist[j]
                icm_it_0_m = icm_it_n_pose_hist[j]
                
                od1_v = mat2vectPose(od1_m)
                od2_v = mat2vectPose(od2_m) 
                icm_it_0_v = mat2vectPose(icm_it_0_m) 
            
                prev_iter_pose_memory_nth_it  = insert_measurement(prev_iter_pose_memory_nth_it , icm_it_0_v) 
                odometry_1_memory_nth_it   = insert_measurement(odometry_1_memory_nth_it , od1_v)
                odometry_2_memory_nth_it   = insert_measurement(odometry_2_memory_nth_it , od2_v)
                
                
                """
                 # ojo que acá Para que procese las ultimas dos poses estoy poniendo en los tiempos futuros valores 0, lo cual está forzando un cierre de lazo
                """
            elif j >= (revolutions): 
                
                curr_Pcloud = obs_hist[j-2]
                next_Pcloud = obs_hist[j-1]
                
                # NO DEBO LEER NADA PORQUE SE PASARÍA EL ÍNDICE
                x0 = prev_iter_pose_memory_nth_it[:,0]
                
                prev_iter_pose_memory_nth_it  = insert_measurement(prev_iter_pose_memory_nth_it , np.zeros(6)) 
                odometry_1_memory_nth_it   = insert_measurement(odometry_1_memory_nth_it , np.zeros(6))
                odometry_2_memory_nth_it   = insert_measurement(odometry_2_memory_nth_it , np.zeros(6))
                
                #estimo con icm
                icm_nth_it_pose = getICMpose3D_nthIt_w_obs(x0, 
                                                 prev_iter_pose_memory_nth_it,
                                                 corrected_pose_memory_nth_it,
                                                 odometry_1_memory_nth_it,   
                                                 odometry_2_memory_nth_it,
                                                 local_map_fifo.get_all_clouds(),
                                                 local_map_fifo_2.get_all_clouds(),
                                                 curr_Pcloud,
                                                 next_Pcloud,
                                                 itN_k_odo_1, itN_k_odo_2, itN_k_cont, itN_k_obs, itN_k_height)
               
                
                
                #guardo pose corregida
                corrected_pose_memory_nth_it   = insert_measurement(corrected_pose_memory_nth_it , icm_nth_it_pose)
                x_0_hist.append(x0)
                x_f_hist.append(icm_nth_it_pose)
                
                T_icm_nth_it = np.zeros((4,4))
                #Translation (esta forma de guardarlo se debe a la función de ploteo)
                T_icm_nth_it[0,3] = icm_nth_it_pose[0]
                T_icm_nth_it[1,3] = icm_nth_it_pose[1]
                T_icm_nth_it[2,3] = icm_nth_it_pose[2]
                T_icm_nth_it[3,3] = 1
                
                T_icm_nth_it[:3,:3] = icm.getRotMatrix3D(icm_nth_it_pose[3],
                                                         icm_nth_it_pose[4],
                                                         icm_nth_it_pose[5])
                poses_itN.append(T_icm_nth_it)
                
                new_world_pts = cam2WorldPoints(curr_Pcloud, T_icm_nth_it)    
                local_map_fifo.add_point_cloud(new_world_pts)
                local_map_fifo_2.add_point_cloud(new_world_pts)
                
                
            else: #ingreso mediciones y estimo con icm normalmente
                od1_m = odometry_1_pose_hist[j]
                od2_m = odometry_2_pose_hist[j]
                icm_it_0_m = icm_it_n_pose_hist[j]
                
                od1_v = mat2vectPose(od1_m)
                od2_v = mat2vectPose(od2_m) 
                icm_it_0_v = mat2vectPose(icm_it_0_m) 
                
                # antes que lo desplace con un valor nuevo,
                # el valor que está en (t+1) pasa a ser (t)
                x0 = prev_iter_pose_memory_nth_it[:,0]
                prev_iter_pose_memory_nth_it  = insert_measurement(prev_iter_pose_memory_nth_it , icm_it_0_v) 
                odometry_1_memory_nth_it   = insert_measurement(odometry_1_memory_nth_it , od1_v)
                odometry_2_memory_nth_it   = insert_measurement(odometry_2_memory_nth_it , od2_v)
                
                curr_Pcloud = obs_hist[j-2]
                next_Pcloud = obs_hist[j-1]
                
                if j==2:
                    #estimo con icm sin el mapa porque no hay mapa, entonces tampoco puedo usar el potencial de observaciones
                    icm_nth_it_pose = getICMpose3D_nthIt_w_obs(x0, 
                                                         prev_iter_pose_memory_nth_it,
                                                         corrected_pose_memory_nth_it,
                                                         odometry_1_memory_nth_it,   
                                                         odometry_2_memory_nth_it,
                                                         np.zeros(3), #pongo cero el mapa porque no hay mapa en la 1er iteracion
                                                         np.zeros(3), #pongo cero el mapa porque no hay mapa en la 1er iteracion
                                                         curr_Pcloud,
                                                         next_Pcloud,
                                                         itN_k_odo_1, itN_k_odo_2, itN_k_cont, itN_k_obs, itN_k_height)
                else:
                    
                    """
                    OJO QUE LOS PUNTOS DEL LOCAL MAP SON CON REFERENCIA A LA POSE CORREGIDA
                    Y LOS PUNTOS DEL MAPA CON LOS QUE COMPARO SON DE LA ITERACIÓN ANTERIOR
                    """
                    #estimo con icm
                    icm_nth_it_pose = getICMpose3D_nthIt_w_obs(x0, 
                                                     prev_iter_pose_memory_nth_it,
                                                     corrected_pose_memory_nth_it,
                                                     odometry_1_memory_nth_it,   
                                                     odometry_2_memory_nth_it,
                                                     local_map_fifo.get_all_clouds(),
                                                     local_map_fifo_2.get_all_clouds(),
                                                     curr_Pcloud,
                                                     next_Pcloud,
                                                     itN_k_odo_1, itN_k_odo_2, itN_k_cont, itN_k_obs, itN_k_height)
                
                
                #guardo pose corregida
                corrected_pose_memory_nth_it   = insert_measurement(corrected_pose_memory_nth_it , icm_nth_it_pose)
                
                x_0_hist.append(x0)
                x_f_hist.append(icm_nth_it_pose)
                
                T_icm_nth_it = np.zeros((4,4))
                #Translation (esta forma de guardarlo se debe a la función de ploteo)
                T_icm_nth_it[0,3] = icm_nth_it_pose[0]
                T_icm_nth_it[1,3] = icm_nth_it_pose[1]
                T_icm_nth_it[2,3] = icm_nth_it_pose[2]
                T_icm_nth_it[3,3] = 1
                
                T_icm_nth_it[:3,:3] = icm.getRotMatrix3D(icm_nth_it_pose[3],
                                                         icm_nth_it_pose[4],
                                                         icm_nth_it_pose[5])
                poses_itN.append(T_icm_nth_it)
                
                """
                OJO QUE LOS PUNTOS DEL LOCAL MAP SON CON REFERENCIA A LA POSE CORREGIDA
                Y LOS PUNTOS DEL MAPA CON LOS QUE COMPARO SON DE LA ITERACIÓN ANTERIOR
                """
                new_world_pts = cam2WorldPoints(curr_Pcloud, T_icm_nth_it)    
                local_map_fifo.add_point_cloud(new_world_pts)
                local_map_fifo_2.add_point_cloud(new_world_pts)
                
                
                
    plotICMTrajectory(odometry_1_pose_hist, odometry_2_pose_hist, poses_itN, iters+1)
    # plotICMSeparateEstimations(x_0_hist, x_f_hist, iters+1)
    plt.pause(1)
        
    return 1


















