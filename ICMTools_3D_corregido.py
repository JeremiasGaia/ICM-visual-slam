#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov  8 16:24:52 2024

@author: jeremias
"""
import numpy as np
from numba import njit, prange
from scipy.optimize import minimize
from scipy.spatial import KDTree
# import open3d as o3d
from collections import deque
import matplotlib.pyplot as plt
# from icm_con_dataset_HASH_MAP import fx,fy,cx,cy

import multiprocessing as mp
from multiprocessing import Pool
# import open3d as o3d

# import mapTools_V2 as mpt
import mapTools_V3 as mpt


CAM_HEIGHT = 0.014 # 0.4 = 40 cm
# SCALE_CONSTANT_OBS = 1e-5 #0.01
SCALE_CONSTANT_OBS = 1e-5 #0.01 1e-5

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



@njit(cache=True)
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



@njit(cache=True)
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


@njit(cache=True)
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
       
    ang_jac   =  k_angle * calcAngleVariationJacobian(pose_memory, x_t)
    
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

    
@njit(cache=True)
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
    


@njit(cache=True)
def calcZPotential3D(x_t):
    
    return (CAM_HEIGHT - x_t[2])**2

@njit
def calcZPotential3D_jac(x_t):
    retvec=np.zeros(6)
    
    retvec[2]= -2 * (CAM_HEIGHT - x_t[2])
    return retvec

@njit(cache=True)
def calcContinuityPotential3D(pose_array, x_t):
    """
    arrays have the following structure
    
    pose
    
    [x(t-2)      x(t-1)]
    [y(t-2)      y(t-1)]
    [z(t-2)      z(t-1)]
    [phi(t-2)    phi(t-1)]
    [theta(t-2)  theta(t-1)]
    [psi(t-2)    psi(t-1)]
    
    memoria de saltos odomérticos 
    
    [x(t-1)      x(t)]
    [y(t-1)      y(t)]
    [z(t-1)      z(t)]
    [phi(t-1)    phi(t)]
    [theta(t-1)  theta(t)]
    [psi(t-1)    psi(t)]
    
    x_t = [ x(t)    ]
          [ y(t)    ]
          [ z(t)    ]
          [ phi(t)  ] 
          [ theta(t)]
          [ psi(t)  ] 
     
    
    """
    Rt_2 = getRotCancellationMatrix3D( pose_array[3,0], pose_array[4,0], pose_array[5,0] ) # R(t-2)
    Rt_1 = getRotCancellationMatrix3D( pose_array[3,1], pose_array[4,1], pose_array[5,1] ) # R(t-1)
    
                               # pose(t-1)        pose(t-2)                        pose(t)   pose(t-1)
    cont_potential = ( Rt_2 @ (pose_array[:,1] - pose_array[:,0] ) ) - ( Rt_1 @ (     x_t - pose_array[:,1] ))
    
    cont_potential[3]= angleRectification(cont_potential[3])
    cont_potential[4]= angleRectification(cont_potential[4])
    cont_potential[5]= angleRectification(cont_potential[5])
    
    
    return cont_potential


@njit(cache=True)
def calcOdometryPotential3D(pose_array, odometry_array, x_t):
    """
    arrays have the following structure
    
    pose
    
    [x(t-2)      x(t-1)]
    [y(t-2)      y(t-1)]
    [z(t-2)      z(t-1)]
    [phi(t-2)    phi(t-1)]
    [theta(t-2)  theta(t-1)]
    [psi(t-2)    psi(t-1)]
    
    memoria de saltos odomérticos 
    
    [x(t-1)      x(t)]
    [y(t-1)      y(t)]
    [z(t-1)      z(t)]
    [phi(t-1)    phi(t)]
    [theta(t-1)  theta(t)]
    [psi(t-1)    psi(t)]
    
    x_t = [ x(t)    ]
          [ y(t)    ]
          [ z(t)    ]
          [ phi(t)  ] 
          [ theta(t)]
          [ psi(t)  ] 
     
    
    """
    
    Rt_1     = getRotCancellationMatrix3D( pose_array[3,1]    , pose_array[4,1]    , pose_array[5,1])     # R(t-1) en la pose anterior
    Rt_1_est = getRotCancellationMatrix3D( odometry_array[3,0], odometry_array[4,0], odometry_array[5,0] ) # R(t-1) en la pose estimada x^ 
    
    
    odom_potential = (Rt_1 @ ( x_t - pose_array[:,1] )) - (Rt_1_est @ ( odometry_array[:,1] - odometry_array[:,0]))
             
    odom_potential[3]= angleRectification(odom_potential[3])
    odom_potential[4]= angleRectification(odom_potential[4])
    odom_potential[5]= angleRectification(odom_potential[5])
    
    return odom_potential




@njit
def my_potentials_func3D(x_t, pose_memory, d_od_memory, in_od_memory, k_odo_1, k_odo_2, k_cont, k_heigth):
    
    cp        = calcContinuityPotential3D(pose_memory, x_t) #cont potential
        
    odo_pot_1 =  calcOdometryPotential3D(pose_memory, d_od_memory, x_t) #odometry potential 1
    odo_pot_2 =  calcOdometryPotential3D(pose_memory, in_od_memory, x_t) #odometry potential 2
    
    
    od_pot_1 = k_odo_1 * odo_pot_1.T @ odo_pot_1 
    od_pot_2 = k_odo_2 * odo_pot_2.T @ odo_pot_2 
    cont_pot = k_cont * cp.T @ cp
    
    z_pot = k_heigth* calcZPotential3D(x_t)
    
    retval = od_pot_1 + od_pot_2 + cont_pot + z_pot
    
    # print("odo 1:\t {}, odo 2:\t {}, cont:\t {} retval:\t {}".format(od_pot_1, od_pot_2, cont_pot, retval))

    return retval

@njit 
def my_potentials_jac_3D(x_t, pose_memory, d_od_memory, in_od_memory, k_odo_1, k_odo_2, k_cont, k_heigth):
    
    Rt_1      =  getRotCancellationMatrix3D( pose_memory[3,1]    , pose_memory[4,1]    , pose_memory[5,1])     # R(t-1) en la pose anterior
    
    odo_pot_1 =  calcOdometryPotential3D(pose_memory, d_od_memory, x_t) #odometry potential 1
    odo_pot_2 =  calcOdometryPotential3D(pose_memory, in_od_memory, x_t) #odometry potential 2
    cont_pot  =  calcContinuityPotential3D(pose_memory, x_t) #cont potential
    z_jac     =  k_heigth*calcZPotential3D_jac(x_t)
    
    
    odo_jac_1 =  2*k_odo_1 * Rt_1.T @ odo_pot_1
    odo_jac_2 =  2*k_odo_2 * Rt_1.T @ odo_pot_2
    cont_jac  = -2*k_cont * Rt_1.T @ cont_pot
    
    retval = odo_jac_1 + odo_jac_2 + cont_jac + z_jac
    
    return retval


def getICMpose3D(x_0,pose_memory, d_od_memory, in_od_memory, k_odo_1, k_odo_2, k_cont, k_heigth):
    
    """
    arrays have the following structure
    
    pose
    
    [x(t-2)      x(t-1)]
    [y(t-2)      y(t-1)]
    [z(t-2)      z(t-1)]
    [phi(t-2)    phi(t-1)]
    [theta(t-2)  theta(t-1)]
    [psi(t-2)    psi(t-1)]
    
    memoria de saltos odomérticos 
    
    [x(t-1)      x(t)]
    [y(t-1)      y(t)]
    [z(t-1)      z(t)]
    [phi(t-1)    phi(t)]
    [theta(t-1)  theta(t)]
    [psi(t-1)    psi(t)]
    
    x_t = [ x(t)    ]
          [ y(t)    ]
          [ z(t)    ]
          [ phi(t)  ] 
          [ theta(t)]
          [ psi(t)  ] 
     
    
    """
 
    x = minimize(my_potentials_func3D,
                    x0 = x_0, 
                    args = (pose_memory, d_od_memory, in_od_memory, k_odo_1, k_odo_2, k_cont, k_heigth),
                    method ='BFGS',
                    jac= my_potentials_jac_3D,
                    tol= 1e-3,
                    options={'gtol': 1e-3,'disp': False}
                    )
   
    
    
    return x.x  


"""
@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
@@@@@@@@@@@@@@@@@@@@@@@@@   3D CON OBSERVACIONES  @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
"""

@njit(cache=True)
def getRotMatrixDerivatives3D(roll, pitch,yaw):
    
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
    ],dtype=np.float64)
    
    # Matrices de rotación derivadas respecto de su ángulo
    
    Rx_der=np.array([[0.0,      0.0,          0.0      ],
                     [0.0, -np.sin(roll), -np.cos(roll)],
                     [0.0,  np.cos(roll), -np.sin(roll)] ],dtype=np.float64)
    
    Ry_der=np.array([[-np.sin(pitch), 0.0,  np.cos(pitch)],
                     [    0.0,        0.0,     0.0       ],
                     [-np.cos(pitch), 0.0, -np.sin(pitch)] ],dtype=np.float64)
    
    Rz_der=np.array([[-np.sin(yaw), -np.cos(yaw), 0.0 ],
                     [ np.cos(yaw), -np.sin(yaw), 0.0 ],
                     [    0.0,          0.0,      0.0 ] ],dtype=np.float64)
    
    
    # Derivadas de la matriz de rotación R = R_z @ R_y @ R_x respecto de cada angulo
    
    # Derivative respect to phi
    R_prime_phi   = R_z @ R_y @ Rx_der
    
    # Derivative respect to theta
    R_prime_theta = R_z @ Ry_der @ R_x
    
    # Derivative respect to psi
    R_prime_psi   = Rz_der @ R_y @ R_x
    
    # r_mat = R_z @ R_y @ R_x
    
    
    return  R_prime_phi, R_prime_theta, R_prime_psi




@njit(cache=True)
def calcObservationsJacobian3D_V2(cam_calib_mat, curr_img_pixels, curr_depths, spatial_hash_map, spatial_hash_grid, x_t):
    
    acc_error = np.zeros(6)
    
    error_val = np.array([-1.0, -1.0, -1.0])
    
    cs = spatial_hash_map["cell_size"] 
    
    R_prime_phi, R_prime_theta, R_prime_psi = getRotMatrixDerivatives3D(x_t[3], x_t[4], x_t[5])
           
    fx, fy = cam_calib_mat[0, 0], cam_calib_mat[1, 1]
    cx, cy = cam_calib_mat[0, 2], cam_calib_mat[1, 2]
    
    transform = np.eye(4)
    transform[:3, 3] = x_t[:3]
    transform[:3, :3] = getRotMatrix3D(x_t[3], x_t[4], x_t[5])
    
    w_pts = mpt.img2WorldPoints2(curr_img_pixels, curr_depths, cx, cy, fx, fy, transform)
    
    queryCloud = mpt.world2CurrentCam(w_pts, transform)
    
    
    # penalization = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    penalization = np.ones(6)
    
    jacmat =np.zeros((3,6))
    jacmat[0,0] = -1
    jacmat[1,1] = -1
    jacmat[2,2] = -1
    
    for pt in queryCloud:
        
        nearest_pt = mpt.findNearestInHash(spatial_hash_grid, cs, pt)
        
        # condicion con spatial hash no optimizado
        # if np.all(nearest_pt==None): ## si no encuentra un punto cercano continue
    
        # condicion con spatial hash optimizado
        if np.all(nearest_pt== error_val ):
            
            acc_error +=  penalization
        
        else:
            
            
            jacmat[:,3] = np.ascontiguousarray(R_prime_phi.T)   @ pt
            jacmat[:,4] = np.ascontiguousarray(R_prime_theta.T) @ pt
            jacmat[:,5] = np.ascontiguousarray(R_prime_psi.T)   @ pt
            
            acc_error +=  2* (jacmat.T @ (pt-nearest_pt) ) 
        
        
    # obs_jac[3] = angleRectification(obs_jac[3])
    # obs_jac[4] = angleRectification(obs_jac[4])
    # obs_jac[5] = angleRectification(obs_jac[5])
    
    return acc_error/len(queryCloud)

"""
desbloquear este
"""

# def calcObservationsPotential3D_V2(cam_calib_mat, map_hash_rep, curr_img_pixels, curr_depths, x_t):
            
#     fx, fy = cam_calib_mat[0, 0], cam_calib_mat[1, 1]
#     cx, cy = cam_calib_mat[0, 2], cam_calib_mat[1, 2]
    
#     transform = np.eye(4)
#     transform[:3, 3] = x_t[:3]
#     transform[:3, :3] = getRotMatrix3D(x_t[3], x_t[4], x_t[5])
    
#     queryCloud = mpt.img2WorldPoints2(curr_img_pixels, curr_depths, cx, cy, fx, fy, transform)
#     acc_error = 0.0
#     ne=0.0
    
#     cs = map_hash_rep.cell_size
#     gr = map_hash_rep.grid
#     for i in range( len(queryCloud) ):
#         pt = queryCloud[i]
#         nearest_pt = map_hash_rep.nearest(gr, cs, pt)
        
#         # condicion con spatial hash no optimizado
#         # if np.all(nearest_pt==None): ## si no encuentra un punto cercano continue
    
#         # condicion con spatial hash optimizado
#         if np.all(nearest_pt== np.array([-1.0, -1.0, -1.0]) ):
#             acc_error +=  1.0
#             ne+=1
#         else:
#             acc_error +=  (nearest_pt[0] - pt[0])**2 + (nearest_pt[1] - pt[1])**2 + (nearest_pt[2] - pt[2])**2
#     print("No encajaron: ", ne)
#     return acc_error/i


# def calcObservationsPotential3D_V2(cam_calib_mat, map_hash_rep, curr_img_pixels, curr_depths, x_t):
            
#     fx, fy = cam_calib_mat[0, 0], cam_calib_mat[1, 1]
#     cx, cy = cam_calib_mat[0, 2], cam_calib_mat[1, 2]
    
#     transform = np.eye(4)
#     transform[:3, 3] = x_t[:3]
#     transform[:3, :3] = getRotMatrix3D(x_t[3], x_t[4], x_t[5])
    
#     # queryCloud = mpt.img2WorldPoints2(curr_img_pixels, curr_depths, cx, cy, fx, fy, transform)
#     w_pts = mpt.img2WorldPoints2(curr_img_pixels, curr_depths, cx, cy, fx, fy, transform)
    
#     queryCloud = mpt.world2CurrentCam(w_pts, transform)
    
#     acc_error = 0.0
#     # ne=0.0
    
#     cs = map_hash_rep.cell_size
#     gr = map_hash_rep.grid
#     for i in range( len(queryCloud) ):
#         pt = queryCloud[i]
        
#         nearest_pt = map_hash_rep.nearest(gr, cs, pt)
#         # condicion con spatial hash optimizado
#         if np.all(nearest_pt== np.array([-1.0, -1.0, -1.0]) ):
#             acc_error +=  1.0
#             # ne+=1
#         else:
#             acc_error +=  (nearest_pt[0] - pt[0])**2 + (nearest_pt[1] - pt[1])**2 + (nearest_pt[2] - pt[2])**2
#     # print("No encajaron: ", ne)
#     return acc_error/i


@njit
def calcObservationsPotential3D_V2_opt(cam_calib_mat, curr_img_pixels, curr_depths, spatial_hash_map, spatial_hash_grid, x_t):
    """
    itera sobre todos los puntos de la nube de consulta y 
    encuentra aquel landmark que está más cerca en términos de la distancia euclídea.
    Luego acumula las distancias 
    """
    acc_error = 0.0 
    cs = spatial_hash_map["cell_size"] 
    error_val = np.array([-1.0, -1.0, -1.0])
    
    fx, fy = cam_calib_mat[0, 0], cam_calib_mat[1, 1]
    cx, cy = cam_calib_mat[0, 2], cam_calib_mat[1, 2]
    
    transform = np.eye(4)
    transform[:3, 3] = x_t[:3]
    transform[:3, :3] = getRotMatrix3D(x_t[3], x_t[4], x_t[5])
    
    w_pts = mpt.img2WorldPoints2(curr_img_pixels, curr_depths, cx, cy, fx, fy, transform)
    
    queryCloud = mpt.world2CurrentCam(w_pts, transform)
    
    for pt in queryCloud:
        
        nearest_pt = mpt.findNearestInHash(spatial_hash_grid, cs, pt)
        
        if np.all(nearest_pt == error_val ):
            acc_error += 1.0
        else:
            acc_error += ((nearest_pt[0] - pt[0])**2 + (nearest_pt[1] - pt[1])**2 + (nearest_pt[2] - pt[2])**2)**(0.5)
    
    return acc_error/len(queryCloud)  


























# @njit
def my_potentials_func3D_w_obs(x_t, pose_memory, d_od_memory, in_od_memory, map_hash_rep, map_grid, curr_img_pixels, curr_depths, cam_calib , k_odo_1, k_odo_2, k_cont, kobs, k_heigth):
    
    
    cp        = calcContinuityPotential3D(pose_memory, x_t) #cont potential
        
    odo_pot_1 =  calcOdometryPotential3D(pose_memory, d_od_memory, x_t) #odometry potential 1
    odo_pot_2 =  calcOdometryPotential3D(pose_memory, in_od_memory, x_t) #odometry potential 2
    
    # obs_v     =  calcObservationsPotential3D_V2(cam_calib, map_hash_rep, map_grid, curr_img_pixels, curr_depths, x_t)
    obs_v     = calcObservationsPotential3D_V2_opt(cam_calib, curr_img_pixels, curr_depths, map_hash_rep, map_grid, x_t)
    
    # ang_pot = calcAngleVariationPotential3D(pose_memory, x_t)
    
    od_pot_1 = k_odo_1 * odo_pot_1.T @ odo_pot_1 
    od_pot_2 = k_odo_2 * odo_pot_2.T @ odo_pot_2 
    cont_pot = k_cont * cp.T @ cp
    obs_pot  = kobs * obs_v * SCALE_CONSTANT_OBS
    z_pot     =  k_heigth * calcZPotential3D(x_t)
    
    
    retval   = od_pot_1 + od_pot_2 + cont_pot + obs_pot + z_pot
    # retval   = od_pot_1 + od_pot_2 + cont_pot + obs_pot
    
    
    
    # print("x_t: [{},{},{},{},{},{}] obs Pot: {}".format(x_t[0], x_t[1], x_t[2], x_t[3], x_t[4], x_t[5], obs_pot))
    # print("odo 1:\t {}, odo 2:\t {}, cont:\t {} , obs:\t {}, retval:\t {}".format(od_pot_1, od_pot_2, cont_pot, obs_pot, retval))
    # print("odo 1:\t {}, odo 2:\t {}, cont:\t {} , obs:\t {}".format(od_pot_1, od_pot_2, cont_pot, obs_pot))

    return retval

# @njit 
def my_potentials_jac_3D_w_obs(x_t, pose_memory, d_od_memory, in_od_memory, map_hash_rep, map_grid, curr_img_pixels, curr_depths, cam_calib , k_odo_1, k_odo_2, k_cont, kobs, k_heigth):
    
    Rt_1      =  getRotCancellationMatrix3D( pose_memory[3,1]    , pose_memory[4,1]    , pose_memory[5,1])     # R(t-1) en la pose anterior
    
    odo_pot_1 =  calcOdometryPotential3D(pose_memory, d_od_memory, x_t) #odometry potential 1
    odo_pot_2 =  calcOdometryPotential3D(pose_memory, in_od_memory, x_t) #odometry potential 2
    cont_pot  =  calcContinuityPotential3D(pose_memory, x_t) #cont potential
    # ob_jac    = calcObservationsJacobian3D(cam_calib, map_hash_rep, curr_img_pixels, curr_depths, x_t, pool)
    ob_jac    = calcObservationsJacobian3D_V2(cam_calib, curr_img_pixels, curr_depths, map_hash_rep, map_grid, x_t)
    
    
    
    odo_jac_1 =  2 * k_odo_1 * Rt_1.T @ odo_pot_1
    odo_jac_2 =  2 * k_odo_2 * Rt_1.T @ odo_pot_2
    cont_jac  = -2 * k_cont  * Rt_1.T @ cont_pot
    
    obs_jac   = kobs * ob_jac * SCALE_CONSTANT_OBS
    z_jac = k_heigth * calcZPotential3D_jac(x_t)
    
    
    retval = odo_jac_1 + odo_jac_2 + cont_jac + obs_jac + z_jac
    
    
    # print("obs_jac: ",obs_jac)
    # retval = odo_jac_1 + odo_jac_2 + cont_jac + obs_jac
    
    return retval

def getICMpose3D_w_obs(x_0, pose_memory, d_od_memory, in_od_memory, map_hash_rep, map_grid, curr_img_pixels, curr_depths, cam_calib, k_odo_1, k_odo_2, k_cont, kobs, k_heigth):
    
    """
    arrays have the following structure
    
    pose
    
    [x(t-2)      x(t-1)]
    [y(t-2)      y(t-1)]
    [z(t-2)      z(t-1)]
    [phi(t-2)    phi(t-1)]
    [theta(t-2)  theta(t-1)]
    [psi(t-2)    psi(t-1)]
    
    memoria de saltos odomérticos 
    
    [x(t-1)      x(t)]
    [y(t-1)      y(t)]
    [z(t-1)      z(t)]
    [phi(t-1)    phi(t)]
    [theta(t-1)  theta(t)]
    [psi(t-1)    psi(t)]
    
    x_t = [ x(t)    ]
          [ y(t)    ]
          [ z(t)    ]
          [ phi(t)  ] 
          [ theta(t)]
          [ psi(t)  ] 
     
    
    """
    # pool2 = Pool(processes=4)
    # print('x_0: [{},{},{},{},{},{}]'.format(x_0[0], x_0[1], x_0[2], x_0[3], x_0[4], x_0[5]))
    x = minimize(my_potentials_func3D_w_obs,
                    x0 = x_0, 
                    args = (pose_memory, d_od_memory, in_od_memory, map_hash_rep, map_grid ,curr_img_pixels, curr_depths,cam_calib, k_odo_1, k_odo_2, k_cont, kobs, k_heigth),
                    method ='BFGS',
                    jac= my_potentials_jac_3D_w_obs,
                    tol= 1e-3,
                    # options={'gtol': 1e-3,'disp': False, 'maxiter':50}
                    options={'gtol': 1e-3,'disp': False, 'norm': 2}
                    )
    # pool2.close()
    # pool2.terminate()
    # pool2.join() 
    # print("----------------------------------------------------------------------------------------------")
    # print('x_0: [{},{},{},{},{},{}]'.format(x_0[0], x_0[1], x_0[2], x_0[3], x_0[4], x_0[5]))
    # print('x_f: [{},{},{},{},{},{}]'.format(x.x[0], x.x[1], x.x[2], x.x[3], x.x[4], x.x[5]))
    
    return x.x  





















