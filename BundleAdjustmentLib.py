#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug  1 10:27:26 2024

@author: jeremias
"""
import numpy as np
import cv2
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg import expm
from numba import jit
from scipy.linalg import cho_factor, cho_solve
import ICM_indirect_pose_est as icmpe
from pytransform3d import rotations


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


@jit(nopython=True)  
def accumulate_jacobian(curr_matched_points, points3d, cx, cy, fx, fy, curr_pose,h,w):
                          
    
    cnt_good = 0
    proj_3d_point = np.zeros((2, 1))
    point_ref     = np.zeros((3, 1))
    H = np.zeros((6, 6)) # accumulated hessian
    b = np.zeros((6, 1)) # accumulated bias
    # projection = np.zeros_like(ref_px)
    
    cost=0
    
    
    for ind, point in enumerate(points3d):
        
        point2d = (curr_matched_points[ind]).reshape(2,1)
        
        #inside image check
        if  point2d[0][0] > w or point2d[1][0] > h:
            continue      
        
        point_ref[0][0] = point[0]
        point_ref[1][0] = point[1]
        point_ref[2][0] = point[2]
        
        #positive depth check
        if point_ref[2,0] <= 0:
            continue
        
        rotac   = curr_pose[:3,:3].copy()
        traslac = curr_pose[:3,3].copy()
        traslac = traslac.reshape(3,1)
        
        #R*x+t
        point_ref_cam2 = np.dot(rotac, point_ref) + traslac
        
        #positive depth check
        if point_ref_cam2[2,0] <= 0:
            continue

        proj_3d_point[0][0] = fx * point_ref_cam2[0,0] / point_ref_cam2[2,0] + cx # u
        proj_3d_point[1][0] = fy * point_ref_cam2[1,0] / point_ref_cam2[2,0] + cy # v
        
        
        #inside image check
        if  proj_3d_point[0][0] > w or proj_3d_point[1][0] > h:
            continue       
        
        cnt_good += 1
        
        # projection[dr][0] = u
        # projection[dr][1] = v
        
        X = point_ref_cam2[0,0]
        Y = point_ref_cam2[1,0]
        Z = point_ref_cam2[2,0]
        
        Z_inv = 1.0 / Z
        Z2_inv = Z_inv **2
        
        
        error =  point2d - proj_3d_point # original
        
        
        # original
        J = np.zeros((2, 6))
        
        J[0, 0] = -(fx * Z_inv)
        # J[0, 1] = 0
        J[0, 2] = fx * X * Z2_inv
        J[0, 3] = fx * X * Y * Z2_inv
        J[0, 4] = -(fx + fx * X * X * Z2_inv)
        J[0, 5] = fx * Y * Z_inv

        # J[1, 0] = 0
        J[1, 1] = -(fy * Z_inv)
        J[1, 2] = fy * Y * Z2_inv
        J[1, 3] = fy + (fy * Y * Y * Z2_inv)
        J[1, 4] = -(fy * X * Y * Z2_inv)
        J[1, 5] = -(fy * X * Z_inv)
        
       
        H += J.T @ J
        b += - ( J.T @ error )
        cost += np.linalg.norm(error * error)
                
    return H,b,cost,cnt_good
    
    
def bundleAdjustment(curr_fr_matched_points, points3d, cx, cy, fx, fy, T_cur_ref, height , width , iterations):
   
   cost=0
   last_cost=0
   
   
   for iters in range(iterations):
       # print(">>> BA iteration ",iters)
       H,b,cost,cnt_good = accumulate_jacobian(curr_fr_matched_points, points3d, cx, cy, fx, fy, T_cur_ref, height , width)
       
       if(np.linalg.det(H)==0):
         # print("H es singular o casi singular.")
         continue
     
       update = np.linalg.solve(H, b).reshape(6)
       
       if np.isnan(update[0]):
           # print("update is nan")
           break
       
       if iters > 0 and cost > last_cost:
           # print(f"cost increased: {cost}, {last_cost}")
           break
       
       phi=np.array([[    0      , -update[5] ,  update[4] ],
                       [ update[5] ,      0     , -update[3] ],
                       [-update[4] ,  update[3] ,    0 ]
                       ])

       
       rho=np.array([update[0], update[1], update[2]]).reshape(3,1)       
       
       
       
       psi=np.vstack((np.hstack((phi,rho)),np.zeros(4)))
       upd_T21 = expm(psi)
       upd_T21[:3,:3] = rotations.check_matrix(upd_T21[:3,:3])
       T_cur_ref = upd_T21 @ T_cur_ref
       # print(T_cur_ref[:3,:3] @ (T_cur_ref[:3,:3]).T)
        
       
       
       if np.linalg.norm(update) < 1e-6:
           # print("CONVERGED")
           break
       
       last_cost = cost
       
   # print(T_cur_ref[:3,:3] @ (T_cur_ref[:3,:3]).T)
   # a=1
     
   return T_cur_ref, H
   





# # def DirectPoseEstimationMultiLayer(img1, img2, px_ref, depth_ref, T21):
# def DirectPoseEstimationMultiLayer(cx, cy, fx, fy,img1, img2, px_ref, depth_ref, T_cur_ref,iterations):
#     pyramids = 4
#     pyramid_scale = 0.5
#     scales = [1.0, 0.5, 0.25, 0.125]

#     pyr1 = [img1]
#     pyr2 = [img2]

#     for i in range(1, pyramids):
#         pyr1.append(cv2.resize(pyr1[i - 1], None, fx=pyramid_scale, fy=pyramid_scale))
#         pyr2.append(cv2.resize(pyr2[i - 1], None, fx=pyramid_scale, fy=pyramid_scale))

    

#     fxG, fyG, cxG, cyG = fx, fy, cx, cy

#     for level in range(pyramids - 1, -1, -1):
#         px_ref_pyr = [scales[level] * px for px in px_ref]
#         fx = fxG * scales[level]
#         fy = fyG * scales[level]
#         cx = cxG * scales[level]
#         cy = cyG * scales[level]
#         # DirectPoseEstimationSingleLayer(pyr1[level], pyr2[level], px_ref_pyr, depth_ref, T21)
#         last_est_pose =DirectPoseEstimationSingleLayer(cx, cy, fx, fy,pyr1[level], pyr2[level], px_ref_pyr, depth_ref, T_cur_ref,iterations)
#         # T_cur_ref = last_est_pose @ T_cur_ref 
#         T_cur_ref = last_est_pose
        
#     return T_cur_ref





