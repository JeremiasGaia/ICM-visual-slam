#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr  9 12:01:59 2025

@author: jeremias
"""

import cProfile
import pstats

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
import pickle

# #####################################################
#
#               LIBRERIAS HECHAS POR MI
#              
# #####################################################
import poseEstLib_Direct_Indirect as pelib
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

# #####################################################
# Valores para fusion ICM 
# en el apartado del sistema indirecto
# #####################################################
FEAT_K_ODO = 1 
FEAT_K_CONT = 10

# #####################################################
# #####################################################
# Variables globales para sistema directo
# #####################################################
SECTION_HEIGHT = 16
SUBSECTION_HEIGHT = int(SECTION_HEIGHT / 2)#8
MIN_POINTS = 2000
GLOBAL_THRESHOLD=50      
MAX_GLOBAL_THRESHOLD = 100 # máximo 150 porque sino en ambientes sin mucho gradiente se va
# #####################################################

######################################################################
#         variables para ICM
######################################################################
LOCAL_MAP_FIFO_SZ = 1

SYST_ALFA= -2
SYST_BETA= 0.3
SYST_K_DIRECT_ODO   = 1
SYST_K_INDIRECT_ODO = 1
SYST_K_CONT = 10 #10
SYST_K_OBS = 1
SYST_K_HEIGTH = 0
######################################################################
#         VARIABLES DE INICIALIZACIÓN DE CÁMARA  
######################################################################
IMG_FPS    = 30
IMG_WIDTH  = 640
IMG_HEIGTH = 480

# #####################################################




numbers = re.compile(r'(\d+)')

def numericalSort(value):
    parts = numbers.split(value)
    parts[1::2] = map(int, parts[1::2])
    return parts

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

def eliminar_pycaches(directorio='.'):
    # Recorre el directorio y subdirectorios en busca de carpetas __pycache__
    for root, dirs, files in os.walk(directorio):
        for dir_name in dirs:
            if dir_name == '__pycache__':
                pycache_path = os.path.join(root, dir_name)
                print(f'Eliminando {pycache_path}')
                shutil.rmtree(pycache_path)


@njit
def generar_numeros_aleatorios(N, rango_min, rango_max):
    # Inicializamos un array vacío
    numeros_aleatorios = np.empty(N, dtype=np.int32)
    # np.random.seed(0)
    for i in range(N):
        numeros_aleatorios[i] = np.random.randint(rango_min, rango_max + 1)
        
    return numeros_aleatorios


@njit
def testHypothesis(curr_matched_points, wld_points, curr_pose, random_idxs, fx, fy, cx, cy):                              
    
    w_points_l = len(wld_points)
    delta_inlier = 10  # permite un error de hasta 20 píxeles
    nInliers = 0
    proj_3d_point = np.zeros((2, 1))
    point_ref = np.zeros((3, 1))
    inlierMask = np.zeros(w_points_l, dtype=np.int16)

    rotac = np.ones((3, 3), dtype=np.float64)
    traslac = np.ones((3, 1), dtype=np.float64)
    
    rotac[0,0] = curr_pose[0,0]
    rotac[0,1] = curr_pose[0,1]
    rotac[0,2] = curr_pose[0,2]
    
    rotac[1,0] = curr_pose[1,0]
    rotac[1,1] = curr_pose[1,1]
    rotac[1,2] = curr_pose[1,2]
    
    rotac[2,0] = curr_pose[2,0]
    rotac[2,1] = curr_pose[2,1]
    rotac[2,2] = curr_pose[2,2]
    
    traslac[0,0] = curr_pose[0,3]
    traslac[1,0] = curr_pose[1,3]
    traslac[2,0] = curr_pose[2,3]

    inlierMask[random_idxs] = 1  # Marcar los puntos usados para estimar la pose
    
    for h in range(w_points_l):
        if inlierMask[h] == 0:  # Si no es un punto que se haya usado para estimar la pose
            
            point = wld_points[h]
            point2d = curr_matched_points[h].reshape(2, 1)
            
            # R*x + t
            point_ref[:3, 0] = point[:3]
            point_ref_cam2 = rotac @ point_ref + traslac
            
            # Verificación de profundidad positiva
            if point_ref_cam2[2, 0] <= 0:
                continue
            
            # Proyección en el plano de la imagen
            proj_3d_point[0, 0] = fx * point_ref_cam2[0, 0] / point_ref_cam2[2, 0] + cx  # u
            proj_3d_point[1, 0] = fy * point_ref_cam2[1, 0] / point_ref_cam2[2, 0] + cy  # v
            
            dist = point2d - proj_3d_point
            error = np.sqrt(dist[0, 0] ** 2 + dist[1, 0] ** 2)
            
            # Si el error es menor que el umbral, es un inlier
            if error < delta_inlier:
                inlierMask[h] = 1
                nInliers += 1
    
    return nInliers, inlierMask




def getPoseRANSAC(matched_kpts, 
                  reference_world_pts,
                    cx,
                    cy,
                    fx,
                    fy,
                    pose,
                    height ,
                    width ,
                    iterations):
    
    p=0.9999 #success percentage required
    s=8     #N° of points to estimate the model
    e=0.1    # outlier ratio (ej: 0.1 means 10/100 outliers)

    T = np.log10(1-p) / np.log10(1- np.power(1-e, s)) #Number of iterations
    
    T = int(np.ceil(T))
    ll=len(matched_kpts) -1
    
    best_inliers_number = 0
    besTransformHyp = 0
    inliersMask = 0
    
    for r_i in range(T):
        random_idxs = generar_numeros_aleatorios(s, 0, ll)
        

        est_pose, lasth = ba.bundleAdjustment(matched_kpts[random_idxs], 
                                                reference_world_pts[random_idxs], 
                                                cx,
                                                cy,
                                                fx,
                                                fy,
                                                pose,
                                                height ,
                                                width ,
                                                iterations)
            
        
        # inliers_number, mask = testHypothesis(matched_kpts, reference_world_pts, est_pose, random_idxs)
        inliers_number, mask = testHypothesis(matched_kpts, reference_world_pts, est_pose, np.array(random_idxs), fx, fy, cx, cy)
        if inliers_number > best_inliers_number:
            
            besTransformHyp = est_pose
            inliersMask = mask
            
            best_inliers_number = inliers_number
    # print(besTransformHyp[:3,:3]@ (besTransformHyp[:3,:3]).T)
    return besTransformHyp, inliersMask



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





def extract_euler_angles_xyz(R):
    """
    Extrae los ángulos de Euler según la convención 'xyz' a partir de una matriz de rotación.
    """
    assert R.shape == (3, 3), "La matriz debe ser de tamaño 3x3"
    
    # Rotación alrededor de Y afecta la singularidad
    theta_y = -np.arcsin(R[2, 0])  # Rotación alrededor de y
    if np.cos(theta_y) > 1e-6:  # Evitar singularidad
        theta_x = np.arctan2(R[2, 1], R[2, 2])  # Rotación alrededor de x
        theta_z = np.arctan2(R[1, 0], R[0, 0])  # Rotación alrededor de z
    else:  # Gimbal lock: θ_y = ±π/2
        theta_x = np.arctan2(-R[1, 2], R[1, 1])
        theta_z = 0  # No se puede determinar un valor único para θ_z
    
    return theta_x, theta_y, theta_z

@njit
def to3D(px_ref_pyr,depth_ref, cx, cy, fx, fy):
    
    plotter = np.zeros((len(px_ref_pyr),3))
    point_ref=np.zeros(3)
    vect=np.zeros(3)
    idx=0
    for iii,px in enumerate(px_ref_pyr):
        
        depth = depth_ref[iii]
        
        # if depth > 4.0:
        #     continue
          
        point_ref[0] = depth * ((px[0] - cx) / fx)
        point_ref[1] = depth * ((px[1] - cy) / fy)
        point_ref[2] = depth
        
        plotter[idx,:]= point_ref
        idx+=1 
        
    return plotter[:idx]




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



@njit(cache=True)
def applyKalmanFilter(ref_img, ai_depth, r1,r2, r1r2Inv, img_height, img_width, patch_height,zz_idx):
    patch_size = 2 * patch_height
    fused_img_out = ref_img.astype(np.uint16)
    fused_section = np.zeros((patch_size,patch_size),dtype=np.float32)
    
    for rr in range(len(zz_idx[0])):
        row=zz_idx[0][rr]
        col=zz_idx[1][rr]
        # if fused_img_out[row, col] == 0:
        # Ajuste del centro del parche si estamos cerca de los bordes
        start_y = row - patch_height
        start_x = col - patch_height

        # Corrección para no salir de bordes
        if start_y < 0:
            start_y = 0
        if start_y + patch_size > img_height:
            start_y = img_height - patch_size

        if start_x < 0:
            start_x = 0
        if start_x + patch_size > img_width:
            start_x = img_width - patch_size

        # Extraer parches válidos
        orig_section = ref_img[start_y:start_y+patch_size, start_x:start_x+patch_size]
        ai_section   = ai_depth[start_y:start_y+patch_size, start_x:start_x+patch_size]
        
        #el punto de interés le voy a poner una media de los alrededores
        orig_section[patch_height, patch_height] = np.mean(orig_section)
        
        fused_section = ai_section + r2 @ r1r2Inv @ (orig_section - ai_section)
        
        # cv2.imshow("CAM_Depth",        cv2.applyColorMap(cv2.convertScaleAbs(orig_section,   alpha=0.03), cv2.COLORMAP_JET))
        # cv2.imshow("AI_Metric_Depth" , cv2.applyColorMap(cv2.convertScaleAbs(ai_section, alpha=0.03), cv2.COLORMAP_JET))
        # cv2.imshow("Fused Section" ,   cv2.applyColorMap(cv2.convertScaleAbs(fused_section, alpha=0.03), cv2.COLORMAP_JET))
        # cv2.waitKey(1)
        fused_img_out[start_y:start_y+patch_size, start_x:start_x+patch_size] = fused_section

    return fused_img_out


def crear_archivo_trayectoria(nombre_archivo, datos):
    """
    Crea un archivo de texto con datos de trayectoria.

    Args:
        nombre_archivo (str): El nombre del archivo a crear.
        datos (list): Una lista de listas, donde cada sublista representa una línea de datos.
    """

    with open(nombre_archivo, 'w') as archivo:
        # Escribir el encabezado
        archivo.write("# ground truth trajectory\n")
        archivo.write("# timestamp tx ty tz qx qy qz qw\n")

        # Escribir los datos
        for linea in datos:
            archivo.write(f"{linea[0]} {linea[1]} {linea[2]} {linea[3]} {linea[4]} {linea[5]} {linea[6]} {linea[7]}\n")

    return

if __name__ == "__main__":

    """
    arrays have the following structure
    
    pose
    
    [x(t-2)      x(t-1)]
    [y(t-2)      y(t-1)]
    [z(t-2)      z(t-1)]
    [psi(t-2)    psi(t-1)]
    [theta(t-2)  theta(t-1)]
    [phi(t-2)    phi(t-1)]
    
    memoria de saltos odomérticos 
    
    [x(t-1)      x(t)]
    [y(t-1)      y(t)]
    [z(t-1)      z(t)]
    [psi(t-1)    psi(t)]
    [theta(t-1)  theta(t)]
    [phi(t-1)    phi(t)]
    
    x_t = [ x(t)    ]
          [ y(t)    ]
          [ z(t)    ]
          [ psi(t)  ]
          [ theta(t)]
          [ phi(t)  ] 
     
    
    """
    
    feature_odometry_memory= np.zeros((6,2)) #guarda los saltos odometricos indirectos desde t-1 hasta t
    feature_pose_memory = np.zeros((6,2))
    
    system_direct_odometry_memory= np.zeros((6,2)) #guarda los saltos odometricos directos desde t-1 hasta t
    system_indirect_odometry_memory= np.zeros((6,2)) #guarda los saltos odometricos indirectos desde t-1 hasta t
    system_pose_memory = np.zeros((6,2))
    
    
    ###### Inicializacion de la camara con parametrso fr1#########
    ######################################################################
     
    
    
    
    ###### variables asociadas a la optimización directa de pose #########
    ######################################################################
    half_patch_size = 1 #half of the patch sorrounding the pixel for pixel_jacobian_contribution
    num_processes = 2   # para la estimacion de pose
    pool = Pool(processes=num_processes) # para la estimacion de pose
    opt_iterations = 10 #cantidad de iteraciones máxima para la optimizacion de la pose
    #######################################################################
    
    ######################################################################
    ################# VARIABLES ASOCIADAS AL ADAPTIVE THRESHOLD  #########    
    ######################################################################
    adaptive_global_thr = GLOBAL_THRESHOLD
    adaptive_subsect_size  = SUBSECTION_HEIGHT
    adaptive_sect_size = SECTION_HEIGHT
    valores_up = False
    
    
    #############################################################
    #### offsets to be used in pixel_jacobian_contribution ######
    #############################################################
    
    offsets = np.array([(x, y) for x in range(-half_patch_size, half_patch_size + 1)
                                for y in range(-half_patch_size, half_patch_size + 1)], dtype=np.int32)
    #############################################################
    
    
    T_sist_directo = np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]], dtype=np.float64)#pose(t)
    T_sist_indirecto = np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]], dtype=np.float64)#pose(t)
    
    
    
    
    prev_T_sist_directo = np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]], dtype=np.float64) #pose(t-1)
    prev_T_sist_indirecto = np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]], dtype=np.float64)#pose(t-1)
    
    
    indirect_overall_pose  = np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]], dtype=np.float64)#pose(t-1)
    
    
    system_direct_odometry_memory= np.zeros((6,2)) #guarda los saltos odometricos directos desde t-1 hasta t
    system_indirect_odometry_memory= np.zeros((6,2)) #guarda los saltos odometricos indirectos desde t-1 hasta t
    system_pose_memory = np.zeros((6,2))
    
    global_map = mpt.PointCloudMAP()
    
    # se mantiene la estructura fifo de tamaño 1 porque de esta forma es rápido 
    # descartar puntos viejos y sumar puntos nuevos
    local_map = mpt.PointCloudMAP(max_size = LOCAL_MAP_FIFO_SZ )
    
    
    #inicializacion pa quie compile
    mpt.getMapPointCandidates(np.zeros((10,3)), np.zeros((10,3)), 2, Dict.empty( key_type=types.UniTuple(types.int64, 3), value_type=types.ListType(types.float64[:])), 0.5, np.zeros(10))
    
    """
     Matriz de cambio de coordenadas
     para pasar las traslaciones de cam a world
    """
    ctW= np.array([[1,0,0],
                   [0,0,1],
                   [0,1,0]])
    
    """
    <<<<<<<<<< end of setup >>>>>>>>>>>
    
    """
    
    
    
    x_0_hist=[]
    x_0_2_hist = []
    x_f_hist=[]
    poses_direct = []
    poses_indirect = []
    syst_poses_icm = []
    pix_ref_hist = []
    dpt_ref_hist = []
    monitorDePuntosNro = []
    datos_trayectoria = []
    dir_unc_hist = []
    ind_unc_hist = []
    
    init_frame = 0
    end_frame = (3996*2)-1
    first_iteration = True
    with_AI = False
    savefiles = False #False
    patch_height = 2
    
    
    """
            TUM DATASET
        OBTENCION DE LISTA DE IMAGENES 
    """
    # img_dataset_path = "/media/jeremias/SeagateBasic1/Dataset/TUM_RGB-D/rgbd_dataset_freiburg1_xyz/"
    # savefiles_prefix = "rgbd_dataset_freiburg1_xyz"
   
    # img_dataset_path = "/home/jeremias/Documentos/Datasets/rgbd_dataset_freiburg2_desk/"
    # savefiles_prefix = "rgbd_dataset_freiburg2_desk"
    
    # img_dataset_path = "/home/jeremias/Documentos/Datasets/rgbd_dataset_freiburg3_structure_texture_far/"
    # savefiles_prefix = "rgbd_dataset_freiburg3_structure_texture_far"
    
    
    img_dataset_path = "/home/jeremias/Documentos/Datasets/rgbd_dataset_freiburg3_structure_notexture_far/"
    savefiles_prefix = "rgbd_dataset_freiburg3_structure_notexture_far"
    
    
    # img_dataset_path = "/home/jeremias/Documentos/Datasets/rgbd_dataset_freiburg3_nostructure_texture_far/"
    # savefiles_prefix = "rgbd_dataset_freiburg3_nostructure_texture_far"
    
    
    # img_dataset_path = "/home/jeremias/Documentos/Datasets/rgbd_dataset_freiburg3_nostructure_notexture_far/"
    # savefiles_prefix = "rgbd_dataset_freiburg3_nostructure_notexture_far"
    

    # img_dataset_path = "/home/jeremias/Documentos/Datasets/rgbd_dataset_freiburg1_plant/"
    # savefiles_prefix = "rgbd_dataset_freiburg1_plant"
    
    # savefiles_prefix = savefiles_prefix + "_it_0"
    savefiles_prefix = savefiles_prefix + "_PAPER"
    
    save_dir = "EstimationResults/"
    
    
    rgb_file   = img_dataset_path + "rgb.txt"
    depth_file = img_dataset_path + "depth.txt"
    
    rgb_list = tum.read_file_list(rgb_file)
    depth_list = tum.read_file_list(depth_file)

    file_matches = tum.associate(rgb_list, depth_list, offset=0.0, max_difference=0.02)  
    total_files = len(file_matches)
    if "freiburg1" in img_dataset_path:
    
        fx = 517.3  # focal length x
        fy = 516.5  # focal length y
        cx = 318.6  # optical center x
        cy = 255.3  # optical center y
        
        factor = 5000
        d_scale = 1/factor
        
    if "freiburg2" in img_dataset_path:
    
        fx = 520.9  # focal length x
        fy = 521.1  # focal length y
        cx = 325.1  # optical center x
        cy = 249.7  # optical center y
        
        factor = 5000
        d_scale = 1/factor
    
    if "freiburg3" in img_dataset_path:
     	 	 	 
        fx = 535.4  # focal length x
        fy = 539.2  # focal length y
        cx = 320.1  # optical center x
        cy = 247.6  # optical center y
        
        factor = 5000
        d_scale = 1/factor
        
    cam_K = np.array([[fx, 0, cx], 
                      [0, fy, cy], 
                      [0, 0, 1]])
    
    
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
    
    
    
    
    ref_color_image = cv2.imread( img_dataset_path + rgb_list[   file_matches[0][0] ][0])
    ref_gt_depth    = cv2.imread( img_dataset_path + depth_list[ file_matches[0][1] ][0],cv2.IMREAD_ANYDEPTH)
    ref_img_gray    = mrs.rgb_to_grayscale( ref_color_image)  
      
    
    
    if with_AI == True:
        """
        ######################################################################
        #        OBTENCIÓN DE IMAGEN DE PROFUNDIDAD MEJORADA CON IA
        ######################################################################
        """
        
        image = transform({"image": ref_color_image/255})["image"]
        
        prediction = process(device, model, model_type, image, (net_w, net_h),
                          ref_color_image.shape[1::-1], optimize, True) 
        
        xx, yy = getXY(ref_gt_depth, prediction, IMG_HEIGTH, IMG_WIDTH)
        
        alfa,beta = np.linalg.pinv(xx) @ yy 
        
        ai_ref_depth_image = 1/((alfa * prediction) + beta)
        
        r1 = 0.75
        r2 = (1-r1)
            
        patch_size = patch_height *2
        R1 = np.ones((patch_size, patch_size),dtype=np.float32)*r1
        R2 = np.ones((patch_size, patch_size),dtype=np.float32)*r2
        
        r1r2Inv = np.linalg.pinv( R1 + R2 )
        
        auxx=ref_gt_depth.copy()
        z_idx = np.where(auxx==0)
        ref_depth_image = applyKalmanFilter(auxx, ai_ref_depth_image,R1, R2,r1r2Inv, IMG_HEIGTH, IMG_WIDTH, patch_height, z_idx)
        
        
          
        """
        ######################################################################
        ######################################################################
        ######################################################################
        """
    else:
    
        ref_depth_image = ref_gt_depth
    
   
    ind_ref_fr = FrameOpencvVersion(gray_image= ref_img_gray, depth_image= ref_depth_image , K= cam_K) #indirect sistem reference frame
    ind_ref_fr.createReferenceFramePyramid()
    
    #creo un current frame igual al reference frame para que después solamente le tenga que cambiar algunas cosas
    # y no andar creandolo en cada iteracion
    ind_curr_fr = FrameOpencvVersion(gray_image= ref_img_gray, depth_image= ref_depth_image , K= cam_K) #indirect sistem current frame
    
    elapsed_frames = 0
    with cProfile.Profile() as profile:      
        for i in range(1,len(file_matches)):
        
            curr_color_image = cv2.imread( img_dataset_path + rgb_list[   file_matches[i][0] ][0])
            curr_gt_depth    = cv2.imread( img_dataset_path + depth_list[ file_matches[i][1] ][0],cv2.IMREAD_ANYDEPTH)
            curr_img_gray    = mrs.rgb_to_grayscale( ref_color_image)  
            
            if with_AI == True:
            
                """
                ######################################################################
                #        OBTENCIÓN DE IMAGEN DE PROFUNDIDAD MEJORADA CON IA
                ######################################################################
                """
                
                
                image = transform({"image": curr_color_image/255})["image"]
                
                prediction = process(device, model, model_type, image, (net_w, net_h),
                                  curr_color_image.shape[1::-1], optimize, True) 
                
                xx, yy = getXY(curr_gt_depth, prediction, IMG_HEIGTH, IMG_WIDTH)
                
                alfa,beta = np.linalg.pinv(xx) @ yy 
                
                ai_curr_depth_image = 1/((alfa * prediction) + beta)
                
                auxx=curr_gt_depth.copy()
                z_idx = np.where(auxx==0)
                curr_depth_image = applyKalmanFilter(auxx, ai_curr_depth_image,R1, R2,r1r2Inv, IMG_HEIGTH, IMG_WIDTH, patch_height, z_idx)
                
                
                
                
                depth_min = prediction.min()
                depth_max = prediction.max()
                normalized_depth = 255 * (prediction - depth_min) / (depth_max - depth_min)
                normalized_depth *= 3
        
                right_side = np.repeat(np.expand_dims(normalized_depth, 2), 3, axis=2) / 3
                right_side = cv2.applyColorMap(np.uint8(right_side), cv2.COLORMAP_JET)
                
                
                
                
                """
                ######################################################################
                ######################################################################
                ######################################################################
                """
            else:
                curr_depth_image=curr_gt_depth
            
            
            ind_curr_fr.gray_img = curr_img_gray          
            ind_curr_fr.depth_img = curr_depth_image            
            ind_curr_fr.createReferenceFramePyramid()
            
            """
            #############################################################################################################
            #############################################################################################################
            ############################       SISTEMA INDIRECTO                 ########################################
            #############################################################################################################
            #############################################################################################################
            """
            
            for pyr_idx in range(ind_curr_fr.pyramid_levels - 1, -1, -1):
                # print("-----------------------------------------------------------")
                # print("---------------------pyr: ",pyr_idx)
                # print("-----------------------------------------------------------")
                if len(ind_ref_fr.keypoints_pyramid[pyr_idx])< 10 or  len(ind_curr_fr.keypoints_pyramid[pyr_idx])< 10:
                    continue
                
                ret_val = pelib.getMatchingPoints(ind_ref_fr.gray_pyramid[pyr_idx],
                                        ind_ref_fr.keypoints_pyramid[pyr_idx],
                                        ind_ref_fr.descriptors_pyramid[pyr_idx] ,
                                        ind_curr_fr.gray_pyramid[pyr_idx],
                                        ind_curr_fr.keypoints_pyramid[pyr_idx],
                                        ind_curr_fr.descriptors_pyramid[pyr_idx],
                                        1, False)
                ref_matched_kpts , ref_matched_desc, curr_matched_kpts, curr_matched_desc = ret_val
                curr_matched_kpts = np.array(curr_matched_kpts)
                
                if len(ref_matched_kpts) <= 10:
                    skip_ind_frame = True
                    continue
                else:
                    skip_ind_frame = False
                                        
                # puntos en coordenadas de la camara
                reference_w_pts, current_w_pts, curr_matched_kpts_good  = pelib.get3DPoints(ind_ref_fr.depth_pyramid[pyr_idx],
                                                                                              ref_matched_kpts,
                                                                                              ind_curr_fr.depth_pyramid[pyr_idx],
                                                                                              curr_matched_kpts,
                                                                                              ind_curr_fr.inv_K[pyr_idx],
                                                                                              d_scale)
                                        
                cx_scaled = cx * ind_ref_fr.pyramid_scales[pyr_idx]
                cy_scaled = cy * ind_ref_fr.pyramid_scales[pyr_idx]
                fx_scaled = fx * ind_ref_fr.pyramid_scales[pyr_idx]
                fy_scaled = fy * ind_ref_fr.pyramid_scales[pyr_idx]
                
                if len(curr_matched_kpts_good) <= 10:
                    skip_ind_frame = True
                    continue
                else:
                    skip_ind_frame = False
                
                indirect_est_pose, inlier_mask = getPoseRANSAC(curr_matched_kpts_good, 
                                                    reference_w_pts,
                                                    cx_scaled,
                                                    cy_scaled,
                                                    fx_scaled,
                                                    fy_scaled,
                                                    T_sist_indirecto,
                                                    IMG_HEIGTH ,
                                                    IMG_WIDTH ,
                                                    iterations = 5)
                
                inl_idx = np.where(inlier_mask != 0)[0]
                
                
                # After getting rid of the outliers, get a new pose estimation with Inliers only
                indirect_est_pose, indirect_last_H = ba.bundleAdjustment(curr_matched_kpts_good[inl_idx], 
                                                                                reference_w_pts[inl_idx],
                                                                                cx_scaled,
                                                                                cy_scaled,
                                                                                fx_scaled,
                                                                                fy_scaled,
                                                                                T_sist_indirecto,
                                                                                IMG_HEIGTH ,
                                                                                IMG_WIDTH ,
                                                                                iterations = 10) #10 ORIGINAL
                
                T_sist_indirecto = indirect_est_pose
                
            """
            acá lo transformo a coordenadas del mundo y le meto ICM
            PARA REFINAR LA POSE DE SALIDA DEL MÉTODO BASADO EN CARACTERÍSTICAS
            """
            
            new_T_sist_indirecto = np.matmul(prev_T_sist_indirecto, SE3_inverse(T_sist_indirecto))
            
            prev_T_sist_indirecto = new_T_sist_indirecto
            
            indirecta_transformada = np.eye(4)
            indirecta_transformada[:3, :3]  = ctW @ new_T_sist_indirecto[:3, :3] @ ctW.T #ctW cam to world
            indirecta_transformada[:3, 3 ]  = ctW @ new_T_sist_indirecto[:3, 3 ]
            
            ii=Rota.from_matrix(indirecta_transformada[:3, :3])
            theta_x_ind, theta_y_ind, theta_z_ind = ii.as_euler('xyz')
                   
            
            feature_iom= np.array([ indirecta_transformada[0,3],
                            indirecta_transformada[1,3],
                            indirecta_transformada[2,3], 
                            theta_x_ind,
                            theta_y_ind,
                            theta_z_ind]) #indirect accumulated pose measurement x.
            
                      
                       
            if skip_ind_frame == True:
                indirect_last_H_inverse = np.ones((6,6))* 500
                ref_w_pts_icm = np.zeros(2)
                cur_w_pts_icm = np.zeros(2)
            else:
# %%
                indirect_last_H_inverse = np.linalg.pinv(indirect_last_H) # <<<<<<<<<<<<<<<<<<<<<< IMPORTANTE
# %%
                ref_w_pts_icm = reference_w_pts[inl_idx]
                cur_w_pts_icm = current_w_pts[inl_idx]
            
            
            #insert current measurement in the memory
            feature_odometry_memory = insert_measurement(feature_odometry_memory ,feature_iom)
            
            feature_x0=feature_iom
            
            indirect_overall_pose = icmpe.getICMIndirectpose3D(feature_x0, feature_pose_memory, feature_odometry_memory, FEAT_K_ODO, FEAT_K_CONT)
                           
            feature_pose_memory = insert_measurement(feature_pose_memory , indirect_overall_pose)
            
            feature_syst_T_icm = np.zeros((4,4))
            #Translation (esta forma de guardarlo se debe a la función de ploteo)
            feature_syst_T_icm[0,3] = indirect_overall_pose[0]
            feature_syst_T_icm[1,3] = indirect_overall_pose[1]
            feature_syst_T_icm[2,3] = indirect_overall_pose[2]
            feature_syst_T_icm[3,3] = 1
            
            feature_syst_T_icm[:3,:3] = icm.getRotMatrix3D(indirect_overall_pose[3],indirect_overall_pose[4],indirect_overall_pose[5])
            
            poses_indirect.append(feature_syst_T_icm)
            tit_r = "sin realimentar"
            
            
            ind_ref_fr.gray_img = ind_curr_fr.gray_img
            ind_ref_fr.depth_img = ind_curr_fr.depth_img
            ind_ref_fr.createReferenceFramePyramid()
            
            """
            #############################################################################################################
            #############################################################################################################
            ############################       SISTEMA DIRECTO                 ##########################################
            #############################################################################################################
            #############################################################################################################
            """
            #############################################################################################################
            # ################### EXTRACCIÓN DE PUNTOS DE INTERÉS DE LA IMAGEN DE REFERENCIA ############################
            # ###################              y ADAPTIVE TRHESHOLDING                       ############################
            #############################################################################################################
            
            retvals = pelib.getDirectPoints2025(ref_color_image, ref_img_gray, ref_depth_image, IMG_HEIGTH, IMG_WIDTH, adaptive_global_thr, adaptive_subsect_size, adaptive_sect_size, MIN_POINTS, "Reference")
            adaptive_global_thr, adaptive_sect_size,adaptive_subsect_size, px_ref, depths, num_points, skipframe = retvals
    
            dr1 = depths * d_scale
            
            if num_points >= (1.8 *MIN_POINTS) :
                adaptive_global_thr, adaptive_sect_size, adaptive_subsect_size, valores_up = pelib.adaptiveThresholding(adaptive_global_thr, adaptive_sect_size, adaptive_subsect_size, valores_up)
            
            
            pix_ref_hist.append(px_ref)
            dpt_ref_hist.append(dr1)
            
            
            
            # #############################################################################################################
            
            
            direct_est_pose, direct_last_H_inverse, direct_map_pts =  pelib.DirectPoseEstimationMultiLayer(cx, cy, fx, fy, ref_img_gray, curr_img_gray, px_ref, dr1, T_sist_directo, opt_iterations, offsets, half_patch_size, pool)
            
            T_sist_directo = direct_est_pose 
            
            new_T_sist_directo = np.matmul(prev_T_sist_directo, SE3_inverse(T_sist_directo))
            
            prev_T_sist_directo = new_T_sist_directo
            
            
            directa_transformada = np.eye(4)
            directa_transformada[:3, :3]  = ctW @ new_T_sist_directo[:3, :3] @ ctW.T #ctW cam to world
            directa_transformada[:3, 3 ]  = ctW @ new_T_sist_directo[:3, 3 ]
            
            poses_direct.append(directa_transformada)
            
            """
            #############################################################################################################
            #############################################################################################################
            ############################       Fusión con ICM     #######################################################
            #############################################################################################################
            #############################################################################################################
            """      
           
            convention ='xyz'
            dd=Rota.from_matrix(directa_transformada[:3, :3])
            theta_x_dir, theta_y_dir, theta_z_dir   = dd.as_euler(convention)
            
            ii=Rota.from_matrix(indirecta_transformada[:3, :3])
            theta_x_ind, theta_y_ind, theta_z_ind = ii.as_euler('xyz')
            
            
            dom = np.array([directa_transformada[0,3],
                            directa_transformada[1,3],
                            directa_transformada[2,3], 
                            theta_x_dir,
                            theta_y_dir,
                            theta_z_dir])  #direct accumulated pose measurement x
            
            
            
            iom = np.array([ indirecta_transformada[0,3],
                            indirecta_transformada[1,3],
                            indirecta_transformada[2,3], 
                            theta_x_ind,
                            theta_y_ind,
                            theta_z_ind]) #indirect accumulated pose measurement x.
            
            #insert current measurement in the memory
            system_direct_odometry_memory   = insert_measurement(system_direct_odometry_memory , dom)
            system_indirect_odometry_memory = insert_measurement(system_indirect_odometry_memory ,iom)
            
            
            x0=dom
            x0_2=iom
            
            """
            K odometria fijo
            """
            # if (first_iteration) or (SYST_K_OBS==0) :
            #     #no puedo usar puntos de mapa porque todavía no hay mapa
            #     syst_overall_pose = icm.getICMpose3D(dom, 
            #                                     system_pose_memory,
            #                                     system_direct_odometry_memory,
            #                                     system_indirect_odometry_memory,
            #                                     SYST_K_DIRECT_ODO, SYST_K_INDIRECT_ODO, SYST_K_CONT, SYST_K_HEIGTH)
            # else:
                
            #     syst_overall_pose = icm.getICMpose3D_w_obs(dom, 
            #                                                 system_pose_memory,
            #                                                  system_direct_odometry_memory,
            #                                                 system_indirect_odometry_memory,
            #                                                 local_map_hash_repr_CC,
            #                                                 local_map_grid_CC,
            #                                                 px_ref, dr1,
            #                                                 cam_K,
            #                                                 SYST_K_DIRECT_ODO, 
            #                                                 SYST_K_INDIRECT_ODO, 
            #                                                 SYST_K_CONT,
            #                                                 SYST_K_OBS,
            #                                                 SYST_rgbd_dataset_freiburg3_nostructure_notexture_farK_HEIGTH)
             
            """
            K odometria variable
            """
            syst_alfa = SYST_ALFA
            syst_beta = SYST_BETA
            
            ind_unc_measure = np.power( np.prod( np.sqrt( indirect_last_H_inverse.diagonal() ) ), 1/6)
            if np.isnan(ind_unc_measure) or skip_ind_frame:
                ind_unc_measure = 1
            
            dir_unc_measure = np.power( np.prod( np.sqrt( direct_last_H_inverse.diagonal() ) ), 1/6)
            if np.isnan( dir_unc_measure ):
                dir_unc_measure = 1
            
            dir_unc_hist.append(dir_unc_measure)
            ind_unc_hist.append(ind_unc_measure)
            
            
            
            syst_k_direct_odo   = np.exp(syst_alfa*( np.power(dir_unc_measure,syst_beta)))
            syst_k_indirect_odo = np.exp(syst_alfa*( np.power(ind_unc_measure,syst_beta)))  
            
            if (first_iteration) or (SYST_K_OBS==0) :
                #no puedo usar puntos de mapa porque todavía no hay mapa
                syst_overall_pose = icm.getICMpose3D(dom, 
                                                system_pose_memory,
                                                system_direct_odometry_memory,
                                                system_indirect_odometry_memory,
                                                syst_k_direct_odo, syst_k_indirect_odo, SYST_K_CONT, SYST_K_HEIGTH)
            else:
                
                syst_overall_pose = icm.getICMpose3D_w_obs(dom, 
                                                            system_pose_memory,
                                                             system_direct_odometry_memory,
                                                            system_indirect_odometry_memory,
                                                            local_map_hash_repr_CC,
                                                            local_map_grid_CC,
                                                            px_ref, dr1,
                                                            cam_K,
                                                            syst_k_direct_odo, 
                                                            syst_k_indirect_odo, 
                                                            SYST_K_CONT,
                                                            SYST_K_OBS,
                                                            SYST_K_HEIGTH)
                 
                 
            x_0_hist.append(x0)
            x_0_2_hist.append(x0_2)
            x_f_hist.append(syst_overall_pose)
            
            
            system_pose_memory = insert_measurement(system_pose_memory , syst_overall_pose)
            
            syst_T_icm = np.zeros((4,4))
            #Translation (esta forma de guardarlo se debe a la función de ploteo)
            syst_T_icm[0,3] = syst_overall_pose[0]
            syst_T_icm[1,3] = syst_overall_pose[1]
            syst_T_icm[2,3] = syst_overall_pose[2]
            syst_T_icm[3,3] = 1
            
            syst_T_icm[:3,:3] = icm.getRotMatrix3D( syst_overall_pose[3],
                                                    syst_overall_pose[4],
                                                    syst_overall_pose[5])
            
            syst_poses_icm.append(syst_T_icm)
            
            
            
            timstamp = (file_matches[i][0] + file_matches[i][1])/2
            
            quats = Rota.from_matrix(syst_T_icm[:3,:3]).as_quat()
            datos_trayectoria.append([timstamp,
                                      syst_overall_pose[0],
                                      syst_overall_pose[1],
                                      syst_overall_pose[2],
                                      quats[0],
                                      quats[1],
                                      quats[2],
                                      quats[3]])
            
            
            """
            #############################################################################################################
            #############################################################################################################
            ###################################      BLOQUE DE MAPPING  #################################################
            #############################################################################################################
            #############################################################################################################
            """
            elapsed_frames += 1
            
            #osea si es el primer cuadro
            
            if first_iteration:
                elapsed_frames = 0
                
                local_map_hash_repr_WC, local_map_grid_WC, local_map_hash_repr_CC, local_map_grid_CC = mpt.mapHandler(global_map,
                                                                                                                            local_map, 
                                                                                                                            cam_K, 
                                                                                                                            np.eye(4),
                                                                                                                            px_ref,
                                                                                                                            dr1,
                                                                                                                            first_iteration)
                       
            elif  elapsed_frames == 50:
                
                elapsed_frames = 0
                local_map_hash_repr_WC, local_map_grid_WC, local_map_hash_repr_CC, local_map_grid_CC = mpt.mapHandler(global_map,
                                                                                                                        local_map, 
                                                                                                                        cam_K,
                                                                                                                        syst_T_icm,
                                                                                                                        px_ref,
                                                                                                                        dr1,
                                                                                                                        True)
                
            else:
                
                #acá solo me fijo si son visibles, osea si caen dentro de la imagen 
                tracked_pts_nmbr, trackd_pts_mask = mpt.trackMapPoints(local_map.get_all_clouds(), syst_T_icm, IMG_HEIGTH, IMG_WIDTH,  cam_K)
                
               
                map_tracked_pts_pctg = (tracked_pts_nmbr * 100) / len(local_map.get_all_clouds())
                print(f'>>>>>>>>>{i}/{total_files} {map_tracked_pts_pctg:.2f}%')
                
                if (map_tracked_pts_pctg < 95):
                    elapsed_frames = 0
                    local_map_hash_repr_WC, local_map_grid_WC, local_map_hash_repr_CC, local_map_grid_CC = mpt.mapHandler(global_map,
                                                                                                                          local_map, 
                                                                                                                          trackd_pts_mask,
                                                                                                                          cam_K, 
                                                                                                                          syst_T_icm,
                                                                                                                          px_ref,
                                                                                                                          dr1,
                                                                                                                          first_iteration,
                                                                                                                          local_map_hash_repr_WC,
                                                                                                                          local_map_grid_WC
                                                                                                                          )
                    
            # monitorDePuntosNro.append(len(local_map.get_all_clouds()))
            
            if first_iteration:
                # points = local_map.get_all_clouds()
                # geometry = o3d.geometry.PointCloud()
                # geometry.points = o3d.utility.Vector3dVector(points)
                
                # axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0])
                
                # vis = o3d.visualization.Visualizer()
                # vis.create_window()
                # vis.add_geometry(geometry)
                # vis.add_geometry(axis)
                first_iteration = False
                
            else:
                a=1
                # points = local_map.get_all_clouds()
                # geometry.points = o3d.utility.Vector3dVector(points)  # Actualizar los puntos
                # vis.update_geometry(geometry)
                # vis.poll_events()
                # vis.update_renderer()
            
            
            
            
            
            ind_ref_fr.gray_img = ind_curr_fr.gray_img
            ind_ref_fr.depth_img = ind_curr_fr.depth_img
            ind_ref_fr.createReferenceFramePyramid()
            
            ref_depth_image = curr_depth_image.copy()
            ref_color_image = curr_color_image.copy()
            ref_img_gray = curr_img_gray.copy()
            
            
            
            cv2.imshow("img", ref_color_image)
            # cv2.imshow("CAM_Depth", cv2.applyColorMap(cv2.convertScaleAbs(curr_gt_depth,   alpha=0.03), cv2.COLORMAP_JET))
            cv2.imshow("AI_Metric_Depth" , cv2.applyColorMap(cv2.convertScaleAbs(curr_depth_image, alpha=0.03), cv2.COLORMAP_JET))
            # cv2.imshow("_AI_Depth" , right_side)
            cv2.waitKey(1)
        
        
        
        
    
    if savefiles:
        if with_AI ==True:
            crear_archivo_trayectoria(save_dir + "trayectoria_"+ savefiles_prefix +"_AI_Depth"+".txt", datos_trayectoria)
            np.save(save_dir + "poses_direct_" + savefiles_prefix +"_AI_Depth"+".npy", np.array(poses_direct))
            np.save(save_dir + "poses_indirect_" + savefiles_prefix +"_AI_Depth"+ ".npy",np.array(poses_indirect))
            np.save(save_dir + "poses_icm_" + savefiles_prefix +"_AI_Depth"+ ".npy",np.array(syst_poses_icm))
            np.save(save_dir + "MapPoints_" + savefiles_prefix +"_AI_Depth"+ ".npy",global_map.get_all_clouds() )
            
            """
            lo que guardo para las iteraciones N
            """
            
            np.save(save_dir + "poses_direct_itN_" + savefiles_prefix +"_AI_Depth"+".npy", np.array(x_0_hist))
            np.save(save_dir + "poses_indirect_itN_" + savefiles_prefix +"_AI_Depth"+ ".npy",np.array(x_0_2_hist))
            np.save(save_dir + "poses_icm_itN_" + savefiles_prefix +"_AI_Depth"+ ".npy",np.array(x_f_hist))
            np.save(save_dir + "poses_direct_unc_" + savefiles_prefix + "_AI_Depth"+".npy", np.array(dir_unc_hist))
            np.save(save_dir + "poses_indirect_unc_" + savefiles_prefix +"_AI_Depth"+ ".npy",np.array(ind_unc_hist))
            
            # Pickling (Guardar los datos)
            with open(save_dir + "pix_positions_hist_" + savefiles_prefix +"_AI_Depth", "wb") as fp:
                pickle.dump(pix_ref_hist, fp)                
                
            # Pickling (Guardar los datos)
            with open(save_dir + "pix_depths_hist_" + savefiles_prefix +"_AI_Depth", "wb") as fp2:
                pickle.dump(dpt_ref_hist, fp2)
                
                
            """
            profiling results
            """
            results = pstats.Stats(profile)
            results.sort_stats(pstats.SortKey.TIME)
            results.dump_stats(save_dir + "profiling_" + savefiles_prefix +"_AI_Depth"+".prof")
        
        else:
            crear_archivo_trayectoria(save_dir + "trayectoria_"+ savefiles_prefix +"_NO_AI"+".txt", datos_trayectoria)
            np.save(save_dir + "poses_direct_" + savefiles_prefix + "_NO_AI"+".npy", np.array(poses_direct))
            np.save(save_dir + "poses_indirect_" + savefiles_prefix +"_NO_AI"+ ".npy",np.array(poses_indirect))
            np.save(save_dir + "poses_icm_" + savefiles_prefix + "_NO_AI"+".npy",np.array(syst_poses_icm))
            np.save(save_dir + "MapPoints_" + savefiles_prefix + "_NO_AI"+".npy",global_map.get_all_clouds() )
            
            np.save(save_dir + "poses_direct_unc_" + savefiles_prefix + "_NO_AI"+".npy", np.array(dir_unc_hist))
            np.save(save_dir + "poses_indirect_unc_" + savefiles_prefix +"_NO_AI"+ ".npy",np.array(ind_unc_hist))
             
            
            """
            lo que guardo para las iteraciones N
            """
            
            np.save(save_dir + "poses_direct_itN_" + savefiles_prefix +"_NO_AI"+".npy", np.array(x_0_hist))
            np.save(save_dir + "poses_indirect_itN_" + savefiles_prefix +"_NO_AI"+ ".npy",np.array(x_0_2_hist))
            np.save(save_dir + "poses_icm_itN_" + savefiles_prefix +"_NO_AI"+ ".npy",np.array(x_f_hist))
            
            # Pickling (Guardar los datos)
            with open(save_dir + "pix_positions_hist_" + savefiles_prefix +"_NO_AI", "wb") as fp:
                pickle.dump(pix_ref_hist, fp)
            # Pickling (Guardar los datos)
            with open(save_dir + "pix_depths_hist_" + savefiles_prefix +"_NO_AI", "wb") as fp2:
                pickle.dump(dpt_ref_hist, fp2)
                
            """
            profiling results
            """
            results = pstats.Stats(profile)
            results.sort_stats(pstats.SortKey.TIME)
            results.dump_stats(save_dir + "profiling_" + savefiles_prefix +"_NO_AI"+".prof")

    # Cerrar el pool cuando ya no se necesita
    pool.close()
    pool.terminate()
    pool.join() 
    # vis.destroy_window()
    # cam_pipeline.stop()
    
    cv2.destroyAllWindows()
    
    
    
    fig_title = "Pose Estimation"
    fig, axs = plt.subplots(6)
    # plt.title(fig_title)
    x_0_hist   = np.array(x_0_hist)
    x_0_2_hist = np.array(x_0_2_hist) 
    x_f_hist   = np.array(x_f_hist)
    
    axs[0].plot(x_0_hist[:,0],'r')
    axs[0].plot(x_0_2_hist[:,0],'g')
    axs[0].plot(x_f_hist[:,0],'b')
    axs[0].set_title(fig_title)
    axs[0].set_xlabel("x")
    axs[0].grid()
    
    axs[1].plot(x_0_hist[:,1],'r')
    axs[1].plot(x_0_2_hist[:,1],'g')
    axs[1].plot(x_f_hist[:,1],'b')
    axs[1].set_xlabel("y")
    axs[1].grid()
    
    axs[2].plot(x_0_hist[:,2],'r')
    axs[2].plot(x_f_hist[:,2],'b')
    axs[2].plot(x_0_2_hist[:,2],'g')
    axs[2].set_xlabel("z")
    axs[2].grid()
    
    axs[3].plot(x_0_hist[:,3],'r')
    axs[3].plot(x_0_2_hist[:,3],'g')
    axs[3].plot(x_f_hist[:,3],'b')
    axs[3].set_xlabel("x_angle")
    axs[3].grid()
    
    axs[4].plot(x_0_hist[:,4],'r')
    axs[4].plot(x_0_2_hist[:,4],'g')
    axs[4].plot(x_f_hist[:,4],'b')
    axs[4].set_xlabel("y_angle")
    axs[4].grid()
    
    axs[5].plot(x_0_hist[:,5],'r')
    axs[5].plot(x_0_2_hist[:,5],'g')
    axs[5].plot(x_f_hist[:,5],'b')
    axs[5].set_xlabel("z_angle")
    axs[5].grid()
    
    
    
    poses1   = np.array(poses_direct)
    legend1 = "Direct Odometry Estimation"
    
    poses2   = np.array(poses_indirect)
    legend2 = "Feature Based Odometry Estimation"
    
    poses3   = np.array(syst_poses_icm)
    legend3 = "ICM Estimation"
    
    x1_world = poses1[:, 0, 3]
    y1_world = poses1[:, 1, 3]
    z1_world = poses1[:, 2, 3] 
    
    x2_world = poses2[:, 0, 3]
    y2_world = poses2[:, 1, 3]
    z2_world = poses2[:, 2, 3] 
    
    x3_world = poses3[:, 0, 3]
    y3_world = poses3[:, 1, 3]
    z3_world = poses3[:, 2, 3] 
    
    
    # Ploteo de la trayectoria 2D
    fig = plt.figure()
    
    ax = fig.add_subplot(111)
    ax.set_title(fig_title)
    ax.plot(x1_world, y1_world, label=legend1, color='red')#,linewidth=0.5)
    # ax.scatter(x1_world, y1_world, color='black', s=10)
    
    ax.plot(x2_world, y2_world, label=legend2, color='green')#,linewidth=0.5)
    # ax.scatter(x2_world, y2_world, color='red')
    
    ax.plot(x3_world, y3_world, label=legend3, color='blue')#,linewidth=0.5)
    # ax.scatter(x3_world, y3_world, color='red')
    
    # Etiquetas de los ejes
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    
    # Put a legend to the right of the current axis
    # ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    ax.legend(loc='upper right')
    ax.set_aspect('equal', 'box')
    
    plt.show()
    plt.grid()
    
    plt.savefig("StructureNoTexture.png",dpi=600)
    # axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0])
    
    # points1 = global_map.get_all_clouds()
    # point_cloud = o3d.geometry.PointCloud()
    # point_cloud.points = o3d.utility.Vector3dVector(points1)
    # o3d.visualization.draw_geometries([point_cloud, axis])
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    # points = global_map.get_all_clouds()
    # vol = (np.max(points[:,0]) - np.min(points[:,0])) * (np.max(points[:,1]) - np.min(points[:,1])) * (np.max(points[:,2]) - np.min(points[:,2]))
    # nmbr   = len(points)
    # cell_size = (vol/nmbr)**(1/3)
    # # spatial hash map representation
    # spH_globalMapRep = mpt.SpatialHash(points, 0.6)
    # points_f = spH_globalMapRep.get_all_points()
    # point_cloud = o3d.geometry.PointCloud()
    # point_cloud.points = o3d.utility.Vector3dVector(points_f)
    # o3d.visualization.draw_geometries([point_cloud])
    
    # import open3d as o3d
    # points = local_map.get_all_clouds()
    # point_cloud = o3d.geometry.PointCloud()
    # point_cloud.points = o3d.utility.Vector3dVector(points)
    # o3d.visualization.draw_geometries([point_cloud])
    
    















            