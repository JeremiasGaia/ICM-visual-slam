#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Oct 16 10:05:05 2024

@author: jeremias
"""

import numpy as np
import matplotlib.pyplot as plt


# Para una matriz de SE3 de la forma (R,t)
# inverse( (R,t) ) = ( R^-1 , R^-1* (-t) )
# básicamente se cambia la Rotación por su inversa y la traslación por R^-1* (-t)
def SE3_inverse(matrix):
    
    R = matrix[0:3,0:3]
    t = matrix[0:3,3].reshape(3,1)
    # invR = np.linalg.inv(R)
    invR = R.T
    transf_t = np.dot(invR,(-1*t))
    inv_matrix = np.vstack((np.hstack((invR,transf_t)),np.array([0,0,0,1])))
    return inv_matrix

def plot2d(x,y):
    # Ploteo de la trayectoria 2D
    fig = plt.figure()
    ax = fig.add_subplot(111)
    
    # Plotear la trayectoria de la cámara 2d
    ax.plot(x, y, label='Trayectoria de la cámara 2D', color='blue')

    # Plotear las poses individuales (opcional)
    ax.scatter(x, y, color='red')

    # Etiquetas de los ejes
    ax.set_xlabel('Eje X')
    ax.set_ylabel('Eje Y')
    

    # Configurar el aspecto de la gráfica
    # ax.view_init(elev=-180, azim=0)
    ax.legend()
    plt.show()
    plt.grid()
    
def plot3d(x,y,z):
    # Ploteo de la trayectoria 2D
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    
    # Plotear la trayectoria de la cámara 2d
    ax.plot(x, y, z, label='Trayectoria de la cámara 3D', color='blue')

    # Plotear las poses individuales (opcional)
    ax.scatter(x, y, z, color='red')

    # Etiquetas de los ejes
    ax.set_xlabel('Eje X')
    ax.set_ylabel('Eje Y')
    ax.set_zlabel('Eje Z')
    

    # Configurar el aspecto de la gráfica
    # ax.view_init(elev=-180, azim=0)
    ax.legend()
    plt.show()
    plt.grid()
    
    
def plot_camera_trajectory_v3(traj):
    """
    Plotea el movimiento de la cámara en 3D a partir de las poses en SE(3).

    :param poses: traj es la trayectoria en formato lista
    """
    
    concatenated_poses=[]
    
    last_est_pose = traj[0]
    concatenated_poses.append(last_est_pose)
    
    for idx in range(1,len(traj)):
        T_cur_ref = traj[idx]
        cur_pose = np.matmul(last_est_pose, SE3_inverse(T_cur_ref))
        concatenated_poses.append(cur_pose)
        last_est_pose = cur_pose
        
        # concatenated_poses.append(traj[idx])
        
    
    concatenated_poses = np.array(concatenated_poses)
   
    
    x_cam = concatenated_poses[:, 0, 3]
    y_cam = concatenated_poses[:, 1, 3]
    z_cam = concatenated_poses[:, 2, 3] 
    
    # x_world = (-1) * x_cam
    x_world = x_cam
    y_world = z_cam
    z_world = y_cam
    
    plot2d(x_world, y_world)
    plot3d(x_world, y_world, z_world)
    
    
    #ploteo ejes por separado
    fig, axs = plt.subplots(3)
    fig.suptitle('Ejes por separado')
    axs[0].plot(x_cam)
    axs[0].set_ylabel('X')
    
    axs[1].plot(y_cam)
    axs[1].set_ylabel('Y')
    
    axs[2].plot(z_cam)
    axs[2].set_ylabel('Z')
    
    return   

def concatenatePoses(traj):
    concatenated_poses=[]
    
    last_est_pose = traj[0]
    concatenated_poses.append(last_est_pose)
    
    for idx in range(1,len(traj)):
        T_cur_ref = traj[idx]
        cur_pose = np.matmul(last_est_pose, SE3_inverse(T_cur_ref))
        concatenated_poses.append(cur_pose)
        last_est_pose = cur_pose
        
    return np.array(concatenated_poses)

def plot_camera_trajectory_comparison(traj1, traj2, traj3,fig_title, legend1,legend2,legend3):
    
    
    concat_poses1 = concatenatePoses(traj1)
    concat_poses2 = concatenatePoses(traj2)
    concat_poses3 = concatenatePoses(traj3)
    
    # x_world = x_cam
    # y_world = z_cam
    # z_world = y_cam
    x1_world = concat_poses1[:, 0, 3]
    z1_world = concat_poses1[:, 1, 3]
    y1_world = concat_poses1[:, 2, 3] 
    
    x2_world = concat_poses2[:, 0, 3]
    z2_world = concat_poses2[:, 1, 3]
    y2_world = concat_poses2[:, 2, 3] 
    
    x3_world = concat_poses3[:, 0, 3]
    z3_world = concat_poses3[:, 1, 3]
    y3_world = concat_poses3[:, 2, 3] 
    
    
    # Ploteo de la trayectoria 2D
    fig = plt.figure()

    ax = fig.add_subplot(111)
    ax.set_title(fig_title)
    ax.plot(x1_world, y1_world, label=legend1, color='red')
    # ax.scatter(x1_world, y1_world, color='red')
    
    ax.plot(x2_world, y2_world, label=legend2, color='green')
    # ax.scatter(x2_world, y2_world, color='red')
    
    ax.plot(x3_world, y3_world, label=legend3, color='blue')
    # ax.scatter(x3_world, y3_world, color='red')
    
    
    
    # Etiquetas de los ejes
    ax.set_xlabel('Eje X')
    ax.set_ylabel('Eje Y')
    

    # Configurar el aspecto de la gráfica
    # ax.view_init(elev=-180, azim=0)
    # ax.legend()
    # Put a legend to the right of the current axis
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    ax.set_aspect('equal', 'box')
    
    plt.show()
    plt.grid()
    
    return

def plot_camera_trajectory_comparison_icm(poses1, poses2, poses3, fig_title, legend1,legend2,legend3):
        
    # x_world = x_cam
    # y_world = z_cam
    # z_world = y_cam
    x1_world = poses1[:, 0, 3]
    z1_world = poses1[:, 1, 3]
    y1_world = poses1[:, 2, 3] 
    
    x2_world = poses2[:, 0, 3]
    z2_world = poses2[:, 1, 3]
    y2_world = poses2[:, 2, 3] 
    
    x3_world = poses3[:, 0, 3]
    z3_world = poses3[:, 1, 3]
    y3_world = poses3[:, 2, 3] 
    
    
    # Ploteo de la trayectoria 2D
    fig = plt.figure()

    ax = fig.add_subplot(111)
    ax.set_title(fig_title)
    ax.plot(x1_world, y1_world, label=legend1, color='red')
    # ax.scatter(x1_world, y1_world, color='red')
    
    ax.plot(x2_world, y2_world, label=legend2, color='green')
    # ax.scatter(x2_world, y2_world, color='red')
    
    ax.plot(x3_world, y3_world, label=legend3, color='blue')
    # ax.scatter(x3_world, y3_world, color='red')
    
    
    
    # Etiquetas de los ejes
    ax.set_xlabel('Eje X')
    ax.set_ylabel('Eje Y')
    

    # Configurar el aspecto de la gráfica
    # ax.view_init(elev=-180, azim=0)
    # ax.legend()
    # Put a legend to the right of the current axis
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    ax.set_aspect('equal', 'box')
    
    plt.show()
    plt.grid()
    
    
    plot3d(x3_world, y3_world, z3_world)
    
    
    return
def plot_camera_trajectory_uncertainty(traj1, unc1, traj2, unc2, fig_title, legend1,legend2):
    
    concat_poses1 = concatenatePoses(traj1)
    concat_poses2 = concatenatePoses(traj2)
    
    # x_world = x_cam
    # y_world = z_cam
    # z_world = y_cam
    x1_world = concat_poses1[:, 0, 3]
    z1_world = concat_poses1[:, 1, 3]
    y1_world = concat_poses1[:, 2, 3] 
    
    x2_world = concat_poses2[:, 0, 3]
    z2_world = concat_poses2[:, 1, 3]
    y2_world = concat_poses2[:, 2, 3] 
    
    # Ploteo de la trayectoria 2D
    fig = plt.figure()

    ax = fig.add_subplot(111)
    ax.set_title(fig_title)
    # ax.plot(x1_world, y1_world, label=legend1, color='red')
    plt.scatter(x=x1_world, y=y1_world, c=unc1, cmap="summer") 
    plt.colorbar(label="Dir. Syst. Uncertainty") 
    
    # ax.plot(x2_world, y2_world, label=legend2, color='green')
    plt.scatter(x=x2_world, y=y2_world, c=unc2, cmap="viridis") 
    # plt.scatter(x=x2_world, y=y2_world, c=unc2, cmap="summer") 
    plt.colorbar(label="Ind. Syst. Uncertainty")
    
    
    
    # Etiquetas de los ejes
    ax.set_xlabel('Eje X')
    ax.set_ylabel('Eje Y')
    

    # Configurar el aspecto de la gráfica
    # ax.view_init(elev=-180, azim=0)
    # ax.legend()
    # Put a legend to the right of the current axis
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    ax.set_aspect('equal', 'box')
    
    plt.show()
    plt.grid()
    
    return