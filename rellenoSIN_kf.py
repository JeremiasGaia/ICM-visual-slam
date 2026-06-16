#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  3 13:31:42 2025

@author: jeremias
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from numba import njit, types
from numba.typed import Dict
import glob 
import re 
import matplotlib.pyplot as plt
# #####################################################
#
#               LIBRERIAS DE IA
#              
# #####################################################

# import os
# import glob
import torch
# import utils
import cv2
# import argparse
# import time

# import numpy as np

from imutils.video import VideoStream
from midas.model_loader import default_models, load_model

######################################################################
#         VARIABLES DE INICIALIZACIÓN DE CÁMARA  
######################################################################
IMG_FPS    = 30
IMG_WIDTH  = 640
IMG_HEIGTH = 480

numbers = re.compile(r'(\d+)')

def numericalSort(value):
    parts = numbers.split(value)
    parts[1::2] = map(int, parts[1::2])
    return parts



def train_kmeans_hash(data, k):
    """Entrena K-Means y crea una tabla hash para la asignación rápida."""
    data = np.array(data).reshape(-1, 1)
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(data)
    
    # Obtener centroides y ordenarlos
    centroids = np.sort(kmeans.cluster_centers_.flatten())
    
    # Crear diccionario de intervalos en un Dict de Numba
    cluster_map = Dict.empty(
        key_type=types.float64,
        value_type=types.int64
    )
    
    for i in range(len(centroids) - 1):
        cluster_map[centroids[i]] = i
    
    return kmeans, centroids, cluster_map

# @njit
def find_cluster(point, centroids, cluster_map):
    """Encuentra el cluster de un punto en O(1) usando un Dict de Numba."""
    ll= len(centroids) - 1
    
    for i in range(ll ):
        
        
        if centroids[i] <= point < centroids[i + 1]:
            return cluster_map[centroids[i]]
        
    #casos extremos
    if point > centroids[ll]:
        return cluster_map[centroids[ll-1]]
    elif point < centroids[0]:
        return cluster_map[centroids[0]]
    
    return -1  # No debería ocurrir


first_execution = True
def process(device, model, model_type, image, input_size, target_size, optimize, use_camera):
    """
    Run the inference and interpolate.

    Args:
        device (torch.device): the torch device used
        model: the model used for inference
        model_type: the type of the model
        image: the image fed into the neural network
        input_size: the size (width, height) of the neural network input (for OpenVINO)
        target_size: the size (width, height) the neural network output is interpolated to
        optimize: optimize the model to half-floats on CUDA?
        use_camera: is the camera used?

    Returns:
        the prediction
    """
    global first_execution

    if "openvino" in model_type:
        if first_execution or not use_camera:
            print(f"    Input resized to {input_size[0]}x{input_size[1]} before entering the encoder")
            first_execution = False

        sample = [np.reshape(image, (1, 3, *input_size))]
        prediction = model(sample)[model.output(0)][0]
        prediction = cv2.resize(prediction, dsize=target_size,
                                interpolation=cv2.INTER_CUBIC)
    else:
        sample = torch.from_numpy(image).to(device).unsqueeze(0)

        if optimize and device == torch.device("cuda"):
            if first_execution:
                print("  Optimization to half-floats activated. Use with caution, because models like Swin require\n"
                      "  float precision to work properly and may yield non-finite depth values to some extent for\n"
                      "  half-floats.")
            sample = sample.to(memory_format=torch.channels_last)
            sample = sample.half()

        if first_execution or not use_camera:
            height, width = sample.shape[2:]
            print(f"    Input resized to {width}x{height} before entering the encoder")
            first_execution = False

        prediction = model.forward(sample)
        prediction = (
            torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=target_size[::-1],
                mode="bicubic",
                align_corners=False,
            )
            .squeeze()
            .cpu()
            .numpy()
        )

    return prediction

@njit
def getXY(gt_depth, ia_pred, rows, cols):
    
    num_elements = rows*cols
    y = np.zeros(num_elements, dtype=np.float64)
    x = np.zeros((num_elements, 2), dtype=np.float64)
    idx = 0
    for row in range(rows):
        for col in range(cols):
            
            d_rgbd = gt_depth[row,col]
            if(d_rgbd==0):
                continue
            
            y[idx] = 1.0/(d_rgbd)
            x[idx,0] = ia_pred[row,col]
            x[idx,1] = 1.0
            
            idx+=1
            
    return x[:idx],y[:idx]



















[fx,fy,cx,cy,d_scale] = np.load('realsense_params.npy')
###
# Configuraciones y carga de modelos IA
###

print("Initialize Neural Network")

# select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device: %s" % device)


input_path = "input"
output_path = "output"
model_type ="openvino_midas_v21_small_256"
model_weights = default_models[model_type]
optimize=False

model, transform, net_w, net_h = load_model(device, model_weights, model_type, optimize, height=None, square=False)
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True

print("Neural Network Initialized... ")
##
##
##




img_dataset_path = "/home/jeremias/Documentos/datasets_realsense/PabellonCentral/Record_16_9_2024_10_39/*.npy"
imagen_paths=sorted(glob.glob(img_dataset_path), key=numericalSort)

base = 5500
ref_color_image = np.load(imagen_paths[base])
ref_gt_depth = np.load(imagen_paths[base + 1])

image = transform({"image": ref_color_image/255})["image"]

prediction = process(device, model, model_type, image, (net_w, net_h),
              ref_color_image.shape[1::-1], optimize, True) 

depth_min = prediction.min()
depth_max = prediction.max()
normalized_depth = 255 * (prediction - depth_min) / (depth_max - depth_min)
normalized_depth *= 3

right_side = np.repeat(np.expand_dims(normalized_depth, 2), 3, axis=2) / 3
right_side = cv2.applyColorMap(np.uint8(right_side), cv2.COLORMAP_JET)




data = prediction
k = 5*5  # Número de clusters

kmeans, centroids, cluster_map = train_kmeans_hash(data, k)

# %%


mask_img= np.zeros_like(prediction)

for row in range(IMG_HEIGTH):
    for col in range(IMG_WIDTH):
        new_point = prediction[row,col]
        mask_img[row,col] = find_cluster(new_point, centroids, cluster_map) 

        
fixed_depth = np.zeros_like(prediction)
        
# for i in range(int(np.max(mask_img))+1):
    
#     masked_output = np.zeros_like(prediction)
#     m_idx = np.where(mask_img==i)
#     masked_output[m_idx]= mask_img[m_idx]  
#     fixed_depth[m_idx] = np.mean( ref_gt_depth[m_idx] )  
#     # fixed_depth[m_idx] = ref_gt_depth[m_idx] 
#     cv2.imshow("Mask" , masked_output)
#     cv2.waitKey(250)       



half_patch = 100
for i in range(int(np.max(mask_img))+1):
    masked_output = np.zeros_like(prediction)
    m_idx = np.where(mask_img==i)
    
    fixed_depth[m_idx] = ref_gt_depth[m_idx] 
    
    masked_output[m_idx]= mask_img[m_idx]+1
    _, masked_output = cv2.threshold(masked_output, 0, 1, cv2.THRESH_BINARY)
    papa = ref_gt_depth * masked_output
    _, pepe = cv2.threshold(papa, 0, 1, cv2.THRESH_BINARY)
    
    
    diff_idx = np.where(masked_output!=pepe)
    
    cv2.imshow("Test RGB img", ref_color_image)
    cv2.imshow("RGB_Depth", cv2.applyColorMap(cv2.convertScaleAbs(ref_gt_depth,   alpha=0.03), cv2.COLORMAP_JET))
    cv2.imshow("AI_prediction" , right_side)
    cv2.waitKey(1)     
    cv2.imshow("Mask" , masked_output)
    # cv2.imshow("Mask + Depth" , pepe)
    cv2.waitKey(1)     
    print("procesando coso: ",i)
    
    # masked_output = masked_output/255
    for idxx in range(len(diff_idx[0])):
        # print(idxx)
        coord_x = diff_idx[0][idxx]
        coord_y = diff_idx[1][idxx]
        min_x = max(0,coord_x - half_patch)
        min_y = max(0,coord_y - half_patch)
        max_x = min(IMG_HEIGTH, coord_x + half_patch)
        max_y = min(IMG_WIDTH, coord_y + half_patch)
        
        mask_patch = masked_output[min_x : max_x , min_y :max_y]
        true_patch = ref_gt_depth[min_x : max_x , min_y :max_y]
        result_patch = true_patch*mask_patch
        
        # cv2.imshow("mask_patch", mask_patch)
        # cv2.imshow("true_patch", cv2.applyColorMap(cv2.convertScaleAbs(true_patch,   alpha=0.03), cv2.COLORMAP_JET))
        # cv2.imshow("result_patch", cv2.applyColorMap(cv2.convertScaleAbs(result_patch,   alpha=0.03), cv2.COLORMAP_JET))
        # cv2.waitKey(1)   
        
        added = np.median(result_patch[result_patch>0])
        
        if added==0:
            a=1
        fixed_depth[coord_x, coord_y] = added
        
        # plt.subplot(1, 3, 1)
        # plt.imshow(mask_patch)
        
        # plt.subplot(1, 3, 2)
        # plt.imshow(true_patch)
        
        # plt.subplot(1, 3, 3)
        # plt.imshow(result_patch)
        
        # plt.show()
        # plt.clf()

          
        
        a=1
        
         

cv2.imshow("Test RGB img", ref_color_image)
cv2.imshow("RGB_Depth", cv2.applyColorMap(cv2.convertScaleAbs(ref_gt_depth,   alpha=0.03), cv2.COLORMAP_JET))
cv2.imshow("RGB_Depth_fixed", cv2.applyColorMap(cv2.convertScaleAbs(fixed_depth,   alpha=0.03), cv2.COLORMAP_JET))
cv2.imshow("AI_prediction" , right_side)
cv2.waitKey(1)     


# Buscar a qué cluster pertenece un nuevo punto
# new_point = 42.5
# cluster_id = find_cluster(new_point, centroids, cluster_map)
# print(f"El punto {new_point} pertenece al cluster {cluster_id}")






















