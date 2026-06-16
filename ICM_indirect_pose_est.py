#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov  8 16:24:52 2024

@author: jeremias
"""

import numpy as np
from numba import njit
from scipy.optimize import minimize, fmin, check_grad
from time import time
from scipy.spatial.transform import Rotation as Rota
import pytransform3d
import ICMTools_3D_corregido as icmt






@njit                              
def my_PEst_potentials_func3D(x_t, pose_memory, od_memory, k_odo, k_cont):
    
    cp      =  icmt.calcContinuityPotential3D(pose_memory, x_t) #cont potential
        
    odo_pot =  icmt.calcOdometryPotential3D(pose_memory, od_memory, x_t) #odometry potential
    
    
    od_pot = k_odo * odo_pot.T @ odo_pot 
    cont_pot = k_cont * cp.T @ cp
    
    retval = od_pot + cont_pot
    
    return retval



        


@njit 
def my_PEst_potentials_jac_3D(x_t, pose_memory, od_memory, k_odo, k_cont):
    
    Rt_1      =  icmt.getRotCancellationMatrix3D( pose_memory[3,1]    , pose_memory[4,1]    , pose_memory[5,1])     # R(t-1) en la pose anterior
    
    odo_pot =  icmt.calcOdometryPotential3D(pose_memory, od_memory, x_t) #odometry potential
    cont_pot  =  icmt.calcContinuityPotential3D(pose_memory, x_t) #cont potential
    
    odo_jac  =  2* k_odo  * Rt_1.T @ odo_pot
    cont_jac = -2* k_cont * Rt_1.T @ cont_pot
    retval = odo_jac + cont_jac
    
    return retval


def getICMIndirectpose3D(x_0,pose_memory, od_memory, k_odo, k_cont):
    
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
 
    x = minimize(my_PEst_potentials_func3D,
                    x0 = x_0, 
                    args = (pose_memory, od_memory, k_odo, k_cont),
                    method ='BFGS',
                    jac= my_PEst_potentials_jac_3D,
                    tol= 1e-3,
                    options={'gtol': 1e-3,'disp': False}
                    )
   
    
    
    return x.x  























