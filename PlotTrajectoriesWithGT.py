#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr 10 10:55:29 2025

@author: jeremias
"""
import cProfile
import pstats
import poseEstLib_Direct_Indirect as pelib
import numpy as np
import cv2
from numba import njit, types
from numba.typed import Dict

import matplotlib.pyplot as plt
import os
import shutil
from multiprocessing import Pool
from scipy.spatial.transform import Rotation as Rota
import open3d as o3d
import glob 
import re

# #####################################################
#
#               LIBRERIAS HECHAS POR MI
#              
# #####################################################
import MyRealsenseLibOpt as mrs
import BundleAdjustmentLib as ba
from framesClasses import  FrameOpencvVersion
import ICMTools_3D_corregido as icm
import ICM_indirect_pose_est as icmpe
# import ICMTools_nth_iter_tools as nth_it
import mapTools_V3 as mpt
import tumDatasetTools as tum

# #####################################################
#
#               LIBRERIAS DE IA
#              
# #####################################################

# import os
# import glob
import torch
# import utils
# import cv2
# import argparse
# import time

# import numpy as np

from imutils.video import VideoStream
from midas.model_loader import default_models, load_model




# img_dataset_path = "/media/jeremias/SeagateBasic1/Dataset/TUM_RGB-D/rgbd_dataset_freiburg1_xyz/"
# savefiles_prefix = "rgbd_dataset_freiburg1_xyz"

# img_dataset_path = "/media/jeremias/SeagateBasic1/Dataset/TUM_RGB-D/rgbd_dataset_freiburg2_pioneer_360/"
# savefiles_prefix = "rgbd_dataset_freiburg2_pioneer_360"

# img_dataset_path = "/media/jeremias/SeagateBasic1/Dataset/TUM_RGB-D/rgbd_dataset_freiburg2_pioneer_slam/"
# savefiles_prefix = "rgbd_dataset_freiburg2_pioneer_slam"

img_dataset_path = "/home/jeremias/Documentos/Datasets/rgbd_dataset_freiburg2_desk/"
savefiles_prefix = "rgbd_dataset_freiburg2_desk"


# syst_poses_icm = np.load("/home/jeremias/Documentos/SistemaCompletoTesis/CodigosFinales/FinalesConIA/poses_icmAI_depth_Kalman_K_variable_masObs_rgbd_dataset_freiburg1_xyz.npy")
# syst_poses_icm = np.load("/home/jeremias/Documentos/SistemaCompletoTesis/CodigosFinales/FinalesConIA/poses_icmAI_depth_Kalman_K_variable_masObs_rgbd_dataset_freiburg2_pioneer_360.npy")
# syst_poses_icm = np.load("/home/jeremias/Documentos/SistemaCompletoTesis/CodigosFinales/FinalesConIA/poses_icmAI_depth_Kalman_K_variable_masObs_"+savefiles_prefix+".npy")

save_dir = "/home/jeremias/Documentos/SistemaCompletoTesis/CodigosFinales/FinalesConIA/EstimationResults/"

syst_poses_icm = np.load(save_dir + "poses_icm_" + savefiles_prefix +"_AI_Depth"+ ".npy")


rgb_file   = img_dataset_path + "rgb.txt"
depth_file = img_dataset_path + "depth.txt"
gt_file    = img_dataset_path + "groundtruth.txt"

rgb_list      = tum.read_file_list(rgb_file)
depth_list    = tum.read_file_list(depth_file)
gt_trajectory = tum.read_file_list(gt_file)


def quat2RotMatrix(q0,q1,q2,q3):
    
    # First row of the rotation matrix
    r00 = 2 * (q0 * q0 + q1 * q1) - 1
    r01 = 2 * (q1 * q2 - q0 * q3)
    r02 = 2 * (q1 * q3 + q0 * q2)
     
    # Second row of the rotation matrix
    r10 = 2 * (q1 * q2 + q0 * q3)
    r11 = 2 * (q0 * q0 + q2 * q2) - 1
    r12 = 2 * (q2 * q3 - q0 * q1)
     
    # Third row of the rotation matrix
    r20 = 2 * (q1 * q3 - q0 * q2)
    r21 = 2 * (q2 * q3 + q0 * q1)
    r22 = 2 * (q0 * q0 + q3 * q3) - 1
     
    # 3x3 rotation matrix
    rot_matrix = np.array([[r00, r01, r02],
                           [r10, r11, r12],
                           [r20, r21, r22]])
                            
    return rot_matrix



keys = gt_trajectory.keys()

gt_trajectories_history=[]
x_0_hist=[]
x_f_hist=[]

first_it = True

for key in keys:
    
    if first_it:
        tx, ty, tz, qx, qy, qz, qw = gt_trajectory[key]
        
        init_x = float(tx)
        init_y = float(ty)
        init_z = float(tz)
        init_rotmat =  quat2RotMatrix(float(qx), float(qy), float(qz), float(qw))
        first_it = False
        
    aux = np.eye(4)
    
    tx, ty, tz, qx, qy, qz, qw = gt_trajectory[key]
    
    rotmat =  quat2RotMatrix(float(qx), float(qy), float(qz), float(qw))
    
    aux[0,3]= float(tx) - init_x
    aux[1,3]= float(ty) - init_y
    aux[2,3]= float(tz) - init_z
    aux[:3,:3] = init_rotmat @ rotmat
    
    gt_trajectories_history.append(aux)

    
    

    

    
fig_title = "Estimacion con IA  K_variable"

# fig, axs = plt.subplots(3)
# # plt.title(fig_title)
# x_0_hist   = np.array(x_0_hist)
# x_f_hist   = np.array(x_f_hist)

# axs[0].plot(x_0_hist[:,0],'r')
# axs[0].plot(x_f_hist[:,0],'b')
# axs[0].set_title(fig_title)
# axs[0].set_xlabel("x")
# axs[0].grid()

# axs[1].plot(x_0_hist[:,1],'r')
# axs[1].plot(x_f_hist[:,1],'b')
# axs[1].set_xlabel("y")
# axs[1].grid()

# axs[2].plot(x_0_hist[:,2],'r')
# axs[2].plot(x_f_hist[:,2],'b')
# axs[2].set_xlabel("z")
# axs[2].grid()




poses1   = np.array(gt_trajectories_history)
legend1 = "Ground Truth"

poses3   = np.array(syst_poses_icm)
legend3 = "Estimación ICM"

x1_world = poses1[:, 0, 3]
y1_world = poses1[:, 1, 3]
z1_world = poses1[:, 2, 3] 

x3_world = poses3[:, 0, 3]
y3_world = poses3[:, 1, 3]
z3_world = poses3[:, 2, 3] 


# Ploteo de la trayectoria 2D
fig = plt.figure()

ax = fig.add_subplot(111)
ax.set_title(fig_title)
ax.plot(x1_world, y1_world, label=legend1, color='red')
# ax.scatter(x1_world, y1_world, color='red')

ax.plot(x3_world, y3_world, label=legend3, color='blue')
# ax.scatter(x3_world, y3_world, color='red')

# Etiquetas de los ejes
ax.set_xlabel('Eje X')
ax.set_ylabel('Eje Y')

# Put a legend to the right of the current axis
ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
ax.set_aspect('equal', 'box')

plt.show()
plt.grid() 
    
    
    
    
    
    
# %%
    

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    











































