#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr 16 16:06:55 2026

@author: jeremias


------------------------------------------------------------------------------------------------------
            VERSION PARA GENERAR VIDEOS DE TESIS, NO SIRVE PA OTRA COSA
------------------------------------------------------------------------------------------------------

"""


import numpy as np
import cv2
from scipy.linalg import expm
from numba import njit
from multiprocessing import Pool
import MyRealsenseLibOpt as mrs
from skimage.feature import graycomatrix
import matplotlib.pyplot as plt

# #####################################################
# Variables globales para sistema directo
# #####################################################
SECTION_HEIGHT = 16
SUBSECTION_HEIGHT = int(SECTION_HEIGHT / 2)#8
MIN_POINTS = 2000
# GLOBAL_THRESHOLD=50      
# MAX_GLOBAL_THRESHOLD = 100 # máximo 150 porque sino en ambientes sin mucho gradiente se va
GLOBAL_THRESHOLD=50      
MAX_GLOBAL_THRESHOLD = 100 # máximo 150 porque sino en ambientes sin mucho gradiente se va
# #####################################################

PYRAMID_LEVELS = 4
PYRAMID_SCALE = 0.5
SCALES = np.array([1.0, 0.5, 0.25, 0.125])

CANNY_THR= 100#50
SRE_MAX =  0.9#0.90
LRE_MIN =  30#30
LRE_MAX =  250#250



@njit(cache=True)
def getInterpolatedPixelValue_safe(img, x, y):
    # Limitar las coordenadas fuera de la función
    x = min(max(x, 0), img.shape[1] - 1)
    y = min(max(y, 0), img.shape[0] - 1)
    
    return getInterpolatedPixelValue(img, x, y)

@njit(cache=True)
def getInterpolatedPixelValue(img, x, y):
    x1, y1 = int(x), int(y)
    x2 = min(x1 + 1, img.shape[1] - 1)
    y2 = min(y1 + 1, img.shape[0] - 1)

    dx, dy = x - x1, y - y1

    q11 = img[y1, x1]
    q12 = img[y2, x1]
    q21 = img[y1, x2]
    q22 = img[y2, x2]

    interpolated_value = (1 - dx) * (1 - dy) * q11 + dx * (1 - dy) * q21 + (1 - dx) * dy * q12 + dx * dy * q22
    return interpolated_value


# @njit(cache=True)
@njit(cache=True)
def pixel_jacobian_contribution(img1, img2, px, u, v, fx, fy, X, Y, Z, Z_inv, Z2_inv, offsets):
    # Variables de acumulación
    hessian = np.zeros((6, 6))
    bias = np.zeros((6, 1))
    cost_tmp = 0.0
    
    # Array temporales para la reducción
    hessian_tmp = np.zeros((len(offsets), 6, 6))
    bias_tmp = np.zeros((len(offsets), 6, 1))
    cost_tmp_array = np.zeros(len(offsets))
    
    # J_pixel_xi = np.zeros((2, 6))
    # J_img_pixel = np.zeros((2, 1))
    
    for l in range(len(offsets)):
        
        J_pixel_xi = np.zeros((2, 6))
        J_img_pixel = np.zeros((2, 1))
        
        dx = offsets[l, 0]  # uso de índices en lugar de descomposición
        dy = offsets[l, 1]  # uso de índices en lugar de descomposición
        u_offset = u + dx
        v_offset = v + dy
        
        # Calculamos el error entre los valores interpolados de las imágenes
        error = getInterpolatedPixelValue_safe(img1, px[0] + dx, px[1] + dy) - getInterpolatedPixelValue_safe(img2, u_offset, v_offset)
        
        # Calculamos el Jacobiano J_pixel_xi
        J_pixel_xi[0, 0] = fx * Z_inv
        J_pixel_xi[0, 1] = 0
        J_pixel_xi[0, 2] = -(fx * X * Z2_inv)
        J_pixel_xi[0, 3] = -(fx * X * Y * Z2_inv)
        J_pixel_xi[0, 4] = fx + fx * X * X * Z2_inv
        J_pixel_xi[0, 5] = -(fx * Y * Z_inv)

        J_pixel_xi[1, 0] = 0
        J_pixel_xi[1, 1] = fy * Z_inv
        J_pixel_xi[1, 2] = -(fy * Y * Z2_inv)
        J_pixel_xi[1, 3] = -fy - (fy * Y * Y * Z2_inv)
        J_pixel_xi[1, 4] = fy * X * Y * Z2_inv
        J_pixel_xi[1, 5] = fy * X * Z_inv
        
        # Calculamos el gradiente de la imagen
        J_img_pixel[0, 0] = 0.5 * (getInterpolatedPixelValue_safe(img2, u_offset + 1, v_offset) - getInterpolatedPixelValue_safe(img2, u_offset - 1, v_offset))
        J_img_pixel[1, 0] = 0.5 * (getInterpolatedPixelValue_safe(img2, u_offset, v_offset + 1) - getInterpolatedPixelValue_safe(img2, u_offset, v_offset - 1))
   
    
        J = -1.0 * (J_img_pixel.T @ J_pixel_xi).T
        hessian += J @ J.T
        bias += -error * J
        cost_tmp += error * error
    
        
        
    # return hessian_tmp, bias_tmp, cost_tmp_array
    return hessian, bias, cost_tmp


@njit
def worker_accumulate_jacobian(args):
    cx, cy, fx, fy, img1, img2, ref_px_chunk, depth_ref_chunk, T21, offsets, hpf, h, w = args

    # Matrices acumulativas para los resultados parciales
    acc_h = np.zeros((6, 6))
    acc_b = np.zeros((6, 1))
    acc_cost = 0
    cnt_good = 0
    
    # Descomponer la transformación
    # rotac = T21[:3, :3].copy()
    # traslac = T21[:3, 3].reshape(3, 1)

    # for k in range(len(ref_px_chunk)):
    #     px = ref_px_chunk[k]
    #     point_ref = depth_ref_chunk[k] * np.array([(px[0] - cx) / fx, 
    #                                                (px[1] - cy) / fy, 
    #                                                1]).reshape(3, 1)
    # Descomponer la transformación
    
    point_ref = np.ones((3,1))
    
    
    rotac = np.ones((3, 3), dtype=np.float64)
    traslac = np.ones((3, 1), dtype=np.float64)
    
    rotac[0,0] = T21[0,0]
    rotac[0,1] = T21[0,1]
    rotac[0,2] = T21[0,2]
    
    rotac[1,0] = T21[1,0]
    rotac[1,1] = T21[1,1]
    rotac[1,2] = T21[1,2]
    
    rotac[2,0] = T21[2,0]
    rotac[2,1] = T21[2,1]
    rotac[2,2] = T21[2,2]
    
    traslac[0,0] = T21[0,3]
    traslac[1,0] = T21[1,3]
    traslac[2,0] = T21[2,3]

    for k in range(len(ref_px_chunk)):
        px = ref_px_chunk[k]
        # point_ref = depth_ref_chunk[k] * np.array([(px[0] - cx) / fx, 
        #                                             (px[1] - cy) / fy, 
        #                                             1]).reshape(3, 1)
        
        point_ref[0,0] = depth_ref_chunk[k] * ((px[0] - cx) / fx)
        point_ref[1,0] = depth_ref_chunk[k] * ((px[1] - cy) / fy)
        point_ref[2,0] = depth_ref_chunk[k]
        
        # R*x + t
        point_cur = (rotac @ point_ref) + traslac
        
        # Verificar la profundidad
        if point_cur[2, 0] < 0:
            continue

        u = fx * point_cur[0, 0] / point_cur[2, 0] + cx
        v = fy * point_cur[1, 0] / point_cur[2, 0] + cy

        # Verificar si está dentro de la imagen
        if u < hpf or u > w - hpf or v < hpf or v > h - hpf:
            continue

        cnt_good += 1
        X, Y, Z = point_cur[0, 0], point_cur[1, 0], point_cur[2, 0]
        Z_inv = 1.0 / Z
        Z2_inv = Z_inv ** 2

        # Llamar a la función pixel_jacobian_contribution
        aux_hessian, aux_bias, aux_cost_tmp = pixel_jacobian_contribution(
            img1, img2, px, u, v, fx, fy, X, Y, Z, Z_inv, Z2_inv, offsets)

        # Acumular resultados
        acc_h += aux_hessian
        acc_b += aux_bias
        acc_cost += aux_cost_tmp

    return acc_h, acc_b, acc_cost, cnt_good

# Función principal que utiliza multiprocessing para paralelizar accumulate_jacobian
def accumulate_jacobian(cx, cy, fx, fy, img1, img2, ref_px, depth_ref, T21, offsets, hpf, h, w, pool=None, num_processes=2):
    # Dividir ref_px y depth_ref en partes para cada proceso
    num_points = len(ref_px)
    chunk_size = num_points // num_processes

    # Crear listas de chunks
    ref_px_chunks = [ref_px[i:i + chunk_size] for i in range(0, num_points, chunk_size)]
    depth_ref_chunks = [depth_ref[i:i + chunk_size] for i in range(0, num_points, chunk_size)]

    # Preparar argumentos para cada proceso
    args_list = [(cx, cy, fx, fy, img1, img2, ref_px_chunks[i], depth_ref_chunks[i], T21, offsets, hpf, h, w)
                  for i in range(len(ref_px_chunks))]

    # Usar el pool proporcionado o crear uno si no existe
    if pool is None:
        with Pool(processes=num_processes) as pool:
            results = pool.map(worker_accumulate_jacobian, args_list)
    else:
        results = pool.map(worker_accumulate_jacobian, args_list)

    # Inicializar acumuladores finales
    H = np.zeros((6, 6), dtype=np.float64)
    b = np.zeros((6, 1), dtype=np.float64)
    total_cost = 0
    total_cnt_good = 0

    # Sumar los resultados parciales
    for acc_h, acc_b, acc_cost, cnt_good in results:
        H += acc_h
        b += acc_b
        total_cost += acc_cost
        total_cnt_good += cnt_good

    # Normalizar el costo si se tienen buenos puntos
    if total_cnt_good:
        total_cost /= total_cnt_good

    return H, b, total_cost, total_cnt_good
    


@njit
def solvePose(hessian_matrix, bias_vector):
    
    upd = np.linalg.solve(hessian_matrix, bias_vector)
    
    psi      = np.zeros((4, 4), dtype=np.float64)
        
    psi[0, 1] = -upd[5, 0]
    psi[0, 2] =  upd[4, 0]
    psi[0, 3] =  upd[0, 0]
    
    psi[1, 0] =  upd[5, 0]
    psi[1, 2] = -upd[3, 0]
    psi[1, 3] =  upd[1, 0]
    
    psi[2, 0] = -upd[4, 0]
    psi[2, 1] =  upd[3, 0]
    psi[2, 3] =  upd[2, 0]
    
    return upd, psi


def DirectPoseEstimationSingleLayer(cx, cy, fx, fy, left_img, next_img, pixels_ref, depth_ref, T_cur_ref, iterations, offsets, hpf, pool):
    cost = 0
    last_cost = 0
    level_heigth = next_img.shape[0]  # rows
    level_width = next_img.shape[1]   # cols

    for iters in range(iterations):
        H, b, cost, cnt_good = accumulate_jacobian(cx, cy, fx, fy, left_img, next_img, pixels_ref, depth_ref, T_cur_ref, offsets, hpf, level_heigth, level_width, pool)
        
        if np.allclose(np.diag(H), 0):
            continue

        new_p_update, psi = solvePose(H, b)

        if np.isnan(new_p_update[0]):
            print("update is nan")
            break

        if iters > 0 and cost > last_cost:
            break

        upd_T21 = expm(psi)
        T_cur_ref = upd_T21 @ T_cur_ref

        if np.linalg.norm(new_p_update) < 1e-3:
            break

        last_cost = cost

    return T_cur_ref, H



# def DirectPoseEstimationMultiLayer(img1, img2, px_ref, depth_ref, T21):
def DirectPoseEstimationMultiLayer(cx, cy, fx, fy, img1, img2, px_ref, depth_ref, T_cur_ref,iterations, offsets, hpf, pool):
   
    pyr1 = [img1]
    pyr2 = [img2]

    for i in range(1, PYRAMID_LEVELS):
        pyr1.append(cv2.resize(pyr1[i - 1], None, fx=PYRAMID_SCALE, fy=PYRAMID_SCALE))
        pyr2.append(cv2.resize(pyr2[i - 1], None, fx=PYRAMID_SCALE, fy=PYRAMID_SCALE))

    

    fxG, fyG, cxG, cyG = fx, fy, cx, cy

    for level in range(PYRAMID_LEVELS - 1, -1, -1):
        
        px_ref_pyr = SCALES[level] * px_ref
        
        
        fx = fxG * SCALES[level]
        fy = fyG * SCALES[level]
        cx = cxG * SCALES[level]
        cy = cyG * SCALES[level]
        last_est_pose, lastH =DirectPoseEstimationSingleLayer(cx, cy, fx, fy,pyr1[level], pyr2[level], px_ref_pyr, depth_ref, T_cur_ref,iterations, offsets, hpf,pool)
        
        T_cur_ref = last_est_pose
        
    hessianinverse = np.linalg.inv(lastH)
    return T_cur_ref, hessianinverse,px_ref_pyr




@njit
def homog(m0, m90, sz): 
    f5_0=0
    f5_90=0
    for i in range(sz):
        for j in range(sz):
            
            ij2 = np.power((i-j),2)
            
            val0=m0[i][j]            
            f5_0 = f5_0 + ( (val0) / (1 + ij2) )
            
            val90=m90[i][j]            
            f5_90 = f5_90 + ( (val90) / (1 + ij2) )
            
    
    return [f5_0, f5_90]

def getHaralickHomogeneity(gray_img):
    
    angles=[0, np.pi/2]      #anlges (in radians) to compute de co-ocurrence Matrix
    levels=256;
    coOcMat = graycomatrix(gray_img, [3], angles , levels, normed=True)  #levels: indicate the number of gray levels counted
    m0  =coOcMat[:,:,0,0]  # co-ocMatrix0
    m90 =coOcMat[:,:,0,1]  # co-ocMatrix90
    sz=len(coOcMat[:,:,0,0])
    
    return homog(m0, m90, sz)

@njit
def getBestTwo(sect, depth_sec, m_size): #m_size matrix size
    # Aplanar ambas matrices
    filas = m_size
   
    valores = sect.flatten()
    profundidades = depth_sec.flatten()

    # Inicializar variables para los dos máximos
    max1 = 0
    max2 = 0
    dpt1=0
    dpt2=0

    # Iterar sobre todos los valores filtrando por profundidad distinta de cero
    for i in range(filas * filas):
        if (profundidades[i] != 0)  and (profundidades[i] <15*1000):
        # if (profundidades[i] != 0):
            if valores[i] > max1:
                max2 = max1
                max1 = valores[i]
                
                dpt2 = dpt1
                dpt1 = profundidades[i]
                
            elif valores[i] > max2:
                max2 = valores[i]
                dpt2 = profundidades[i]

    return max1, max2, dpt1, dpt2

@njit
def getBestThree(sect, depth_sec, m_size): #m_size matrix size
    # Aplanar ambas matrices
    filas = m_size
   
    valores = sect.flatten()
    profundidades = depth_sec.flatten()

    # Inicializar variables para los dos máximos
    max1 = 0
    max2 = 0
    max3 = 0
    dpt1=0
    dpt2=0
    dpt3 = 0

    # Iterar sobre todos los valores filtrando por profundidad distinta de cero
    for i in range(filas * filas):
        if (profundidades[i] != 0) and (profundidades[i] <15*1000):
        # if (profundidades[i] != 0):
            if   valores[i] > max1:
                
                max3 = max2
                max2 = max1
                max1 = valores[i]
                
                dpt3 = dpt2
                dpt2 = dpt1
                dpt1 = profundidades[i]
                
                
            elif valores[i] > max2:
                max3 = max2
                max2 = valores[i]
                
                dpt3 = dpt2
                dpt2 = profundidades[i]
                
            elif valores[i] > max3:
                max3 = valores[i]                
                dpt3 = profundidades[i]
                
    return max1, max2, max3, dpt1, dpt2, dpt3

      
@njit
def getStrongestPixels(gradmax_img, input_depth, height, width, sec_height, sub_sec_height, min_pts, ):
    # WE ONLY SPECIFY HEIGHT BECAUSE SQUARE REGIONS
    
    ind_len = int((height / sec_height) * (width / sec_height)) * (int((sec_height / sub_sec_height) ** 2))
    indexes = np.zeros((ind_len*2, 2), dtype=np.uint16)
    depths = np.zeros((ind_len*2), dtype=np.uint16)
    idx = 0
    ret = True
    
    # Dividir la imagen en secciones de sec_height x sec_height
    for i in range(0, height, sec_height):  
        for j in range(0, width, sec_height):  
            if i + sec_height <= height and j + sec_height <= width:
                section = gradmax_img[i:i + sec_height, j:j + sec_height]
                section_mean = np.mean(section)
                depth_section = input_depth[i:i + sec_height, j:j + sec_height]
                
                # Filtrar valores por encima del umbral
                for l in range(0, sec_height, sub_sec_height):  
                    for m in range(0, sec_height, sub_sec_height):  
                        if l + sub_sec_height <= sec_height and m + sub_sec_height <= sec_height:
                            
                            subsection = section[l:l + sub_sec_height, m:m + sub_sec_height]
                            depth_subsection = depth_section[l:l + sub_sec_height, m:m + sub_sec_height]
                            
                            # Encontrar los dos valres máximos de la subsección y su posición
                            m1,m2,d1,d2 = getBestTwo(subsection, depth_subsection, sub_sec_height)
                            
                            
                            if m1 > section_mean + 10 :
                                subsection_max_idx = np.where(subsection == m1)
                                indexes[idx][0] = subsection_max_idx[1][0] + m + j
                                indexes[idx][1] = subsection_max_idx[0][0] + l + i
                                depths[idx]     = d1
                                idx += 1 
                                subsection[subsection_max_idx[0][0], subsection_max_idx[1][0]] = 0
                                
                            if m2 > section_mean + 10 :
                                subsection_max_idx = np.where(subsection == m2)
                                indexes[idx][0] = subsection_max_idx[1][0] + m + j
                                indexes[idx][1] = subsection_max_idx[0][0] + l + i
                                depths[idx]     = d2
                                idx += 1  

    if idx < min_pts:
        ret = False
    # return indexes[:idx], idx, ret
    return indexes[:idx], depths[:idx], idx, ret

def adaptiveThresholding(curr_global_thr, curr_sect_size, curr_subsect_size, vals_up):
    
    new_global_thr = curr_global_thr
    new_sect_size =  curr_sect_size
    new_subsect_size =  curr_subsect_size
    new_vals_up = vals_up
        
    if (curr_sect_size == SECTION_HEIGHT)and(curr_subsect_size == SUBSECTION_HEIGHT):
    
        if vals_up==True:
            #subo threshold
            new_global_thr = np.ceil( (curr_global_thr+ 10 ) / 10 )*10 # sumo 10 y redondeo al proximo múltiplo  de 10
            new_vals_up = False
        else:
            new_sect_size = 32
            new_subsect_size  = 16
            new_vals_up = True
    
    elif (curr_sect_size == SECTION_HEIGHT/2)and(curr_subsect_size == SUBSECTION_HEIGHT/2): # es decir si pasamos por el caso extremo
        new_sect_size = SECTION_HEIGHT
        new_subsect_size = SUBSECTION_HEIGHT
    
    else: 
        #no estoy en los valores por defecto porque los subí anteriormente y el sistema no los ha bajado
        # y aún así extraigo muchos puntos. Entonces subo threshold
        new_global_thr = np.ceil( (curr_global_thr+ 10 ) / 10 )*10 # sumo 10 y redondeo al proximo múltiplo  de 10
    
    #saturación del valor de threshold para que no haya problemas
    if (curr_global_thr > MAX_GLOBAL_THRESHOLD) or (new_global_thr > MAX_GLOBAL_THRESHOLD) :
        new_global_thr = MAX_GLOBAL_THRESHOLD
    
    return [new_global_thr, new_sect_size, new_subsect_size, new_vals_up]


# ex mainGetPoints
def getDirectPoints(ref_color_image, ref_img_gray, dpth, height, width, adaptive_global_thr, adaptive_subsect_size, adaptive_sect_size, MIN_POINTS): 
    
    skip_frame = False
    
    gradmax = np.zeros_like(ref_color_image)
    gradmax[:,:,0] = mrs.getGradMaxImgJIT(ref_color_image[:,:,0], adaptive_global_thr)
    gradmax[:,:,1] = mrs.getGradMaxImgJIT(ref_color_image[:,:,1], adaptive_global_thr)
    gradmax[:,:,2] = mrs.getGradMaxImgJIT(ref_color_image[:,:,2], adaptive_global_thr)
    ref_gradmax = mrs.rgb_to_grayscale(gradmax)
    
    # first attempt to get the minimum amount of points  # 32/16
    
    global_max_idx, depths, num_points, retval = getStrongestPixels(ref_gradmax, dpth,
                                                                    height,
                                                                    width, 
                                                                    adaptive_sect_size,
                                                                    adaptive_subsect_size,
                                                                    MIN_POINTS)    
    
    
    
    # segundo intento, haciendo ventanas más pequeñas de búsqueda
    if (retval==False):
        if (adaptive_sect_size == SECTION_HEIGHT)and(adaptive_subsect_size == SUBSECTION_HEIGHT): 
            #adapto threshold
            meangrad = np.mean(mrs.normalize_image_float(ref_gradmax, 0, 1))
            [f5_0, f5_90] = getHaralickHomogeneity(ref_img_gray)
            
            reduction_perc = meangrad + ((f5_0 + f5_90) / 2 )
            adaptive_global_thr = adaptive_global_thr * reduction_perc
            
            if adaptive_global_thr < 10: #CASO EXTREMO
                
                # print(len(np.where(ref_gradmax !=0 )[0]))
                adaptive_global_thr=5
                adaptive_subsect_size  = SUBSECTION_HEIGHT / 2
                adaptive_sect_size = SECTION_HEIGHT /2
                # a=1
            
            gradmax[:,:,0] = mrs.getGradMaxImgJIT(ref_color_image[:,:,0], adaptive_global_thr)
            gradmax[:,:,1] = mrs.getGradMaxImgJIT(ref_color_image[:,:,1], adaptive_global_thr)
            gradmax[:,:,2] = mrs.getGradMaxImgJIT(ref_color_image[:,:,2], adaptive_global_thr)
            ref_gradmax = mrs.rgb_to_grayscale(gradmax)
            
            #calculo puntos
            global_max_idx, depths, num_points, retval = getStrongestPixels(ref_gradmax, dpth,
                                                                            height,
                                                                            width, 
                                                                            adaptive_sect_size,
                                                                            adaptive_subsect_size,
                                                                            MIN_POINTS)
            
            if (retval==False):
                skip_frame = True
        
        else:
            #si entro acá es porque elevé los valores y los debo bajar de vuelta
            adaptive_subsect_size  = SUBSECTION_HEIGHT
            adaptive_sect_size = SECTION_HEIGHT
            
            #calculo puntos
            global_max_idx, depths, num_points, retval = getStrongestPixels(ref_gradmax, dpth,
                                                                            height,
                                                                            width, 
                                                                            adaptive_sect_size,
                                                                            adaptive_subsect_size,
                                                                            MIN_POINTS)
            
            if (retval==False ):
                #adapto threshold
                meangrad = np.mean(mrs.normalize_image_float(ref_gradmax, 0, 1))
                [f5_0, f5_90] = getHaralickHomogeneity(ref_img_gray)
                
                reduction_perc = meangrad + ((f5_0 + f5_90) / 2 )
                adaptive_global_thr = adaptive_global_thr * reduction_perc
                adaptive_global_thr = np.floor(adaptive_global_thr/10)*10 # aproximo al anterior múltiplo de 10
                
                if adaptive_global_thr < 10: #caso extremo
                    adaptive_global_thr=5
                    # print(len(np.where(ref_gradmax !=0 )[0]))
                    adaptive_subsect_size  = SUBSECTION_HEIGHT / 2
                    adaptive_sect_size = SECTION_HEIGHT /2
                    
                    
                gradmax[:,:,0] = mrs.getGradMaxImgJIT(ref_color_image[:,:,0], adaptive_global_thr)
                gradmax[:,:,1] = mrs.getGradMaxImgJIT(ref_color_image[:,:,1], adaptive_global_thr)
                gradmax[:,:,2] = mrs.getGradMaxImgJIT(ref_color_image[:,:,2], adaptive_global_thr)
                ref_gradmax = mrs.rgb_to_grayscale(gradmax)
                
                #calculo puntos
                global_max_idx, depths, num_points, retval = getStrongestPixels(ref_gradmax, dpth,
                                                                                height,
                                                                                width, 
                                                                                adaptive_sect_size,
                                                                                adaptive_subsect_size,
                                                                                MIN_POINTS)
                               
                if (retval==False):
                    skip_frame = True
    
        
    
    
    return [adaptive_global_thr, adaptive_sect_size, adaptive_subsect_size, global_max_idx, depths, num_points, skip_frame]    

def getDirectPoints2(ref_color_image, ref_img_gray, dpth, height, width, adaptive_global_thr, adaptive_subsect_size, adaptive_sect_size, MIN_POINTS, title): 
    
    skip_frame = False
    
    gradmax = np.zeros_like(ref_color_image)
    gradmax[:,:,0] = mrs.getGradMaxImgJIT(ref_color_image[:,:,0], adaptive_global_thr)
    gradmax[:,:,1] = mrs.getGradMaxImgJIT(ref_color_image[:,:,1], adaptive_global_thr)
    gradmax[:,:,2] = mrs.getGradMaxImgJIT(ref_color_image[:,:,2], adaptive_global_thr)
    ref_gradmax = mrs.rgb_to_grayscale(gradmax)
    
    # first attempt to get the minimum amount of points  # 32/16
    
    global_max_idx, depths, num_points, retval = getStrongestPixels(ref_gradmax, dpth,
                                                                    height,
                                                                    width, 
                                                                    adaptive_sect_size,
                                                                    adaptive_subsect_size,
                                                                    MIN_POINTS)    
    
    
    
    # segundo intento, haciendo ventanas más pequeñas de búsqueda
    if (retval==False):
        if (adaptive_sect_size == SECTION_HEIGHT)and(adaptive_subsect_size == SUBSECTION_HEIGHT): 
            #adapto threshold
            meangrad = np.mean(mrs.normalize_image_float(ref_gradmax, 0, 1))
            [f5_0, f5_90] = getHaralickHomogeneity(ref_img_gray)
            
            reduction_perc = meangrad + ((f5_0 + f5_90) / 2 )
            adaptive_global_thr = adaptive_global_thr * reduction_perc
            
            if adaptive_global_thr < 10: #CASO EXTREMO
                
                # print(len(np.where(ref_gradmax !=0 )[0]))
                adaptive_global_thr=5
                adaptive_subsect_size  = SUBSECTION_HEIGHT / 2
                adaptive_sect_size = SECTION_HEIGHT /2
                # a=1
            
            gradmax[:,:,0] = mrs.getGradMaxImgJIT(ref_color_image[:,:,0], adaptive_global_thr)
            gradmax[:,:,1] = mrs.getGradMaxImgJIT(ref_color_image[:,:,1], adaptive_global_thr)
            gradmax[:,:,2] = mrs.getGradMaxImgJIT(ref_color_image[:,:,2], adaptive_global_thr)
            ref_gradmax = mrs.rgb_to_grayscale(gradmax)
            
            #calculo puntos
            global_max_idx, depths, num_points, retval = getStrongestPixels(ref_gradmax, dpth,
                                                                            height,
                                                                            width, 
                                                                            adaptive_sect_size,
                                                                            adaptive_subsect_size,
                                                                            MIN_POINTS)
            
            if (retval==False):
                skip_frame = True
        
        else:
            #si entro acá es porque elevé los valores y los debo bajar de vuelta
            adaptive_subsect_size  = SUBSECTION_HEIGHT
            adaptive_sect_size = SECTION_HEIGHT
            
            #calculo puntos
            global_max_idx, depths, num_points, retval = getStrongestPixels(ref_gradmax, dpth,
                                                                            height,
                                                                            width, 
                                                                            adaptive_sect_size,
                                                                            adaptive_subsect_size,
                                                                            MIN_POINTS)
            
            if (retval==False ):
                #adapto threshold
                meangrad = np.mean(mrs.normalize_image_float(ref_gradmax, 0, 1))
                [f5_0, f5_90] = getHaralickHomogeneity(ref_img_gray)
                
                reduction_perc = meangrad + ((f5_0 + f5_90) / 2 )
                adaptive_global_thr = adaptive_global_thr * reduction_perc
                adaptive_global_thr = np.floor(adaptive_global_thr/10)*10 # aproximo al anterior múltiplo de 10
                
                if adaptive_global_thr < 10: #caso extremo
                    adaptive_global_thr=5
                    # print(len(np.where(ref_gradmax !=0 )[0]))
                    adaptive_subsect_size  = SUBSECTION_HEIGHT / 2
                    adaptive_sect_size = SECTION_HEIGHT /2
                    
                    
                gradmax[:,:,0] = mrs.getGradMaxImgJIT(ref_color_image[:,:,0], adaptive_global_thr)
                gradmax[:,:,1] = mrs.getGradMaxImgJIT(ref_color_image[:,:,1], adaptive_global_thr)
                gradmax[:,:,2] = mrs.getGradMaxImgJIT(ref_color_image[:,:,2], adaptive_global_thr)
                ref_gradmax = mrs.rgb_to_grayscale(gradmax)
                
                #calculo puntos
                global_max_idx, depths, num_points, retval = getStrongestPixels(ref_gradmax, dpth,
                                                                                height,
                                                                                width, 
                                                                                adaptive_sect_size,
                                                                                adaptive_subsect_size,
                                                                                MIN_POINTS)
                               
                if (retval==False):
                    skip_frame = True
    
        
    if skip_frame ==False :    
        plot_gray = np.zeros((height, width, 3), dtype = np.uint8) #solo para debug
        plot_gray[:,:,0] = ref_img_gray
        plot_gray[:,:,1] = ref_img_gray
        plot_gray[:,:,2] = ref_img_gray
        circles = plot_gray
        for coords in global_max_idx:     
            cv2.circle(circles, (coords[0],coords[1]), 1, (0,255,0), 2)   
            
        cv2.imshow('Maximum Gradients ' + title, ref_gradmax)
        cv2.imshow('Selected Pixels ' + title, circles)
        cv2.waitKey(1)
    
    return [adaptive_global_thr, adaptive_sect_size, adaptive_subsect_size, global_max_idx, depths, num_points, skip_frame]    



def getMatchingPoints(kf_img, kf_keypoints, kf_descriptors , curr_img, curr_img_keypoints, curr_img_descriptors, delay_, plot_mtches=False,):
    
    # Emparejar características
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(kf_descriptors, curr_img_descriptors, k=2)

    # Aplicar ratio test para obtener buenos emparejamientos
    good_matches = []
    matched_kf_points=[]
    matched_cu_points=[]
    
    
    for m, n in matches:
        # print(m.queryIdx)
        matched_kf_points.append(kf_keypoints[m.queryIdx])
        matched_cu_points.append(curr_img_keypoints[m.trainIdx].pt)
        
        if m.distance < 0.4 * n.distance:
            good_matches.append(m)
    
        
    
        
    # Extraer los puntos correspondientes en ambas imágenes
    # points1 = [kf_keypoints[m.queryIdx].pt for m in good_matches].reshape(-1, 1, 2)
    # points2 = [curr_img_keypoints[m.trainIdx].pt for m in good_matches].reshape(-1, 1, 2)
    points1 = [kf_keypoints[m.queryIdx].pt for m in good_matches]
    points2 = [curr_img_keypoints[m.trainIdx].pt for m in good_matches]
    
    descriptors1 = [kf_descriptors[m.queryIdx] for m in good_matches]
    descriptors2 = [curr_img_descriptors[m.trainIdx] for m in good_matches]
    
    if plot_mtches:
        # # Drawmatches.
        # plt.figure()
        # img3 = cv2.drawMatches(kf_img, kf_keypoints, curr_img, curr_img_keypoints,good_matches,None,flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        # plt.imshow(img3),plt.show()
        
        img3 = cv2.drawMatches(kf_img, kf_keypoints, curr_img, curr_img_keypoints,good_matches,None,flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        cv2.imshow('matches',img3)
        cv2.waitKey(delay_)
        
    return [points1, descriptors1, points2, descriptors2, good_matches]


@njit
def pix2cam( depth1, camera_matrix_inv, depth_scale, px):
    
    Z = depth1[ int(px[1]), int(px[0]) ]* depth_scale #leo la imagen de profundidad y multiplico por la depth scale
    
    if (Z==0):
        ret = False
    else:
        ret = True
        
    # Coordenadas homogéneas del punto
    p = np.array([px[0], px[1], 1])
    
    # Convertir a coordenadas métricas del mundo
    
    p_cam = Z * np.dot(camera_matrix_inv, p)


    # print("Punto en la imagen: ", p)
    # print("Punto en la camara : ",P)
    # print("----------------------------------")
    
    return ret, p_cam

# ###### Función original NO BORRAR PARA QUE QUEDE DE CONSULTA
# @njit
# def get3DPoints(depth_map, kpts,cam_inv_K, scale):
    
#     world_points = np.zeros((len(kpts),3))
#     good_matched_kpts =  np.zeros((len(kpts),2))
    
#     for i,pt in enumerate(kpts):
        
#         ret, point3d = pix2cam( depth_map, cam_inv_K, scale, pt)
        
#         if ret==False:
#             continue
        
#         world_points[i] = point3d
#         good_matched_kpts[i] = pt
        
#     return world_points, good_matched_kpts

@njit
def get3DPoints(ref_depth_map, ref_kpts, curr_depth_map, curr_kpts, cam_inv_K, scale):
    idx=0
    ll=len(ref_kpts)
    ref_world_points  = np.zeros((ll,3))
    cur_world_points = np.zeros((ll,3))
    good_curr_matched_kpts =  np.zeros((ll,2))
    
    for i in range(ll):
        
        ref_pt = ref_kpts[i]
        cur_pt = curr_kpts[i]
        
        ret, ref_point3d = pix2cam( ref_depth_map, cam_inv_K, scale, ref_pt)
        if ret==False:
            continue
        
        
        ret, cur_point3d = pix2cam( curr_depth_map, cam_inv_K, scale, cur_pt)
        if ret==False:
            continue
        
        ref_world_points[i] = ref_point3d
        cur_world_points[i] = cur_point3d
        good_curr_matched_kpts[i] = cur_pt
        idx += 1  
        
                
        #     return world_points, good_matched_kpts
    return ref_world_points[:idx], cur_world_points[:idx], good_curr_matched_kpts[:idx]

 # return indexes[:idx], depths[:idx], idx, ret










@njit
def glrlm(image, angle=0):
    """
    Calcula la matriz GLRLM para una imagen en un ángulo específico.
    Ángulos: 0 (horizontal), 45, 90 (vertical), 135 grados.
    """
    h, w = image.shape
    # max_gray = np.max(image) + 1  # Niveles de gris
    max_gray = 256
    max_run = max(h, w)  # Longitud máxima de corrida
    glrlm = np.zeros((max_gray, max_run), dtype=np.int32)

    # Definir desplazamientos (dx, dy) para cada ángulo
    if angle == 0:
        dx, dy = 1, 0  # Horizontal
    elif angle == 90:
        dx, dy = 0, 1  # Vertical
    else:
        raise ValueError("Ángulo no válido. Usa 0 o 90.")

    visited = np.zeros_like(image, dtype=np.uint8)

    for y in range(h):
        for x in range(w):
            if visited[y, x]:
                continue
            intensity = image[y, x]
            run_length = 1
            nx, ny = x + dx, y + dy

            while 0 <= nx < w and 0 <= ny < h and image[ny, nx] == intensity:
                run_length += 1
                visited[ny, nx] = 1
                nx += dx
                ny += dy

            glrlm[intensity, run_length - 1] += 1  # Almacenar en GLRLM

    return glrlm

@njit
def sre_lre(glrlm):
    """
    Calcula Short Run Emphasis (SRE) y Long Run Emphasis (LRE).
    """
    max_gray, max_run = glrlm.shape
    P_sum = np.sum(glrlm)

    if P_sum == 0:
        return 0.0, 0.0  # Evitar división por cero

    sre, lre = 0.0, 0.0

    for i in range(max_gray):
        for j in range(max_run):
            P_ij = glrlm[i, j]
            if P_ij > 0:
                sre += P_ij / ((j + 1) ** 2)
                lre += P_ij * ((j + 1) ** 2)

    sre /= P_sum
    lre /= P_sum

    return sre, lre

@njit
def is_all_zeros(matrix):
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if matrix[i, j] != 0:
                return False
    return True


@njit
def getStrongestPixels2025(gray_im, canny_img, gradmax_img, input_depth, height, width, sec_height, sub_sec_height, min_pts, pts_per_block=2):
    # WE ONLY SPECIFY HEIGHT BECAUSE SQUARE REGIONS
    sec_height = int(sec_height)
    sub_sec_height = int(sub_sec_height)
    ind_len = int((height / sec_height) * (width / sec_height)) * (int((sec_height / sub_sec_height) ** 2))
    indexes = np.zeros((ind_len*2, 2), dtype=np.uint16)
    depths = np.zeros((ind_len*2), dtype=np.uint16)
    idx = 0
    ret = True
    
    # fig, axes = plt.subplots(1, 1, figsize=(15, 15))
    # if sec_height==8:
    #     fig, axes = plt.subplots(1, 1, figsize=(15, 15))
        
    # Dividir la imagen en secciones de sec_height x sec_height
    for i in range(0, height, sec_height):  
        for j in range(0, width, sec_height):  
            if i + sec_height <= height and j + sec_height <= width:
                
                
                ###############################################################################################
                ####### calculo de parametros locales para descartar puntos con heurística   ##################
                ###############################################################################################
              
                gray_section  = gray_im[i:i + sec_height, j:j + sec_height]
                canny_section = canny_img[i:i + sec_height, j:j + sec_height]
                
                # if np.all(canny_section):
                #     continue
                if is_all_zeros(canny_section)==True:
                    continue
                # Calcular métricas SRE y LRE en 2 direcciones (horizontal y vertical)
                glrlm_gray_0 = glrlm(gray_section, angle=0)
                sre_gray_0, _ = sre_lre(glrlm_gray_0)
                
                glrlm_gray_90 = glrlm(gray_section, angle=90)
                sre_gray_90, _ = sre_lre(glrlm_gray_90)

                avg_gray_sre = (sre_gray_0 + sre_gray_90)/2
               
                # if sec_height==8:
                #     # fig, axes = plt.subplots(1, 1, figsize=(15, 15))
                #     ax = axes
                #     ax.imshow(gray_section, cmap='gray')
                #     ax.set_xticks([])
                #     ax.set_yticks([])
                #     # ax.set_title(f'{i}{j} S: {avg_sre:.2f}, L: {avg_lre:.2f}', fontsize=8)
                #     ax.set_title(f'S: {avg_gray_sre:.2f}', fontsize=6)
                #     a=1
                
                # agrego la condicion sec_height==8 porque cuando el parche ya es muy pequeño no tiene sentido ver esta condicion
                if (avg_gray_sre >= SRE_MAX) and (sec_height>8):
                    continue
                
                # if (avg_gray_sre >= SRE_MAX): <<<<<----------- Comentado en el orignial
                #     continue
                
                glrlm_canny_0 = glrlm(canny_section, angle=0)
                _, lre_canny_0 = sre_lre(glrlm_canny_0)
                
                glrlm_canny_90 = glrlm(canny_section, angle=90)
                _, lre_canny_90 = sre_lre(glrlm_canny_90)

                # avg_canny_sre = np.mean([sre_canny_0, sre_canny_90])
                avg_canny_lre = (lre_canny_0 + lre_canny_90)/2
                
                if avg_canny_lre < LRE_MIN or avg_canny_lre > LRE_MAX:
                    continue
                ###############################################################################################
                ######################           adaptive thresholding                   ######################
                ###############################################################################################
                
                section = gradmax_img[i:i + sec_height, j:j + sec_height]
                section_mean = np.mean(section)
                depth_section = input_depth[i:i + sec_height, j:j + sec_height]
                
                # Filtrar valores por encima del umbral
                for l in range(0, sec_height, sub_sec_height):  
                    for m in range(0, sec_height, sub_sec_height):  
                        if l + sub_sec_height <= sec_height and m + sub_sec_height <= sec_height:
                            
                            subsection = section[l:l + sub_sec_height, m:m + sub_sec_height]
                            depth_subsection = depth_section[l:l + sub_sec_height, m:m + sub_sec_height]
                            
                            if pts_per_block==3:
                                
                                # Encontrar los tres valres máximos de la subsección y su posición
                                m1,m2,m3,d1,d2,d3 = getBestThree(subsection, depth_subsection, sub_sec_height)
                            
                                if m1 > section_mean + 10 :
                                    subsection_max_idx = np.where(subsection == m1)
                                    indexes[idx][0] = subsection_max_idx[1][0] + m + j
                                    indexes[idx][1] = subsection_max_idx[0][0] + l + i
                                    depths[idx]     = d1
                                    idx += 1 
                                    subsection[subsection_max_idx[0][0], subsection_max_idx[1][0]] = 0
                                    
                                if m2 > section_mean + 10 :
                                    subsection_max_idx = np.where(subsection == m2)
                                    indexes[idx][0] = subsection_max_idx[1][0] + m + j
                                    indexes[idx][1] = subsection_max_idx[0][0] + l + i
                                    depths[idx]     = d2
                                    idx += 1  
                                    
                                if m3 > section_mean + 10 :
                                    subsection_max_idx = np.where(subsection == m3)
                                    indexes[idx][0] = subsection_max_idx[1][0] + m + j
                                    indexes[idx][1] = subsection_max_idx[0][0] + l + i
                                    depths[idx]     = d3
                                    idx += 1  
                            else:
                                # Encontrar los dos valres máximos de la subsección y su posición
                                m1,m2,d1,d2 = getBestTwo(subsection, depth_subsection, sub_sec_height)
                                
                                if m1 > section_mean + 10 :
                                    subsection_max_idx = np.where(subsection == m1)
                                    indexes[idx][0] = subsection_max_idx[1][0] + m + j
                                    indexes[idx][1] = subsection_max_idx[0][0] + l + i
                                    depths[idx]     = d1
                                    idx += 1 
                                    subsection[subsection_max_idx[0][0], subsection_max_idx[1][0]] = 0
                                    
                                if m2 > section_mean + 10 :
                                    subsection_max_idx = np.where(subsection == m2)
                                    indexes[idx][0] = subsection_max_idx[1][0] + m + j
                                    indexes[idx][1] = subsection_max_idx[0][0] + l + i
                                    depths[idx]     = d2
                                    idx += 1  

    if idx < min_pts:
        ret = False
    # return indexes[:idx], idx, ret
    return indexes[:idx], depths[:idx], idx, ret

def getDirectPoints2025(ref_color_image, ref_img_gray, dpth, height, width, adaptive_global_thr, adaptive_subsect_size, adaptive_sect_size, min_pts, title): 
    
    skip_frame = False
    
    gradmax = np.zeros_like(ref_color_image)
    gradmax[:,:,0] = mrs.getGradMaxImgJIT(ref_color_image[:,:,0], adaptive_global_thr)
    gradmax[:,:,1] = mrs.getGradMaxImgJIT(ref_color_image[:,:,1], adaptive_global_thr)
    gradmax[:,:,2] = mrs.getGradMaxImgJIT(ref_color_image[:,:,2], adaptive_global_thr)
    ref_gradmax = mrs.rgb_to_grayscale(gradmax)
    
    gray_blur  = cv2.medianBlur(ref_img_gray, 7)
    canny_img = cv2.Canny(gray_blur, CANNY_THR, CANNY_THR)

    
    
    
    
    
    # first attempt to get the minimum amount of points  # 16/8
    
    global_max_idx, depths, num_points, retval = getStrongestPixels2025(ref_img_gray,
                                                                        canny_img,
                                                                        ref_gradmax,
                                                                        dpth,
                                                                        height,
                                                                        width, 
                                                                        adaptive_sect_size,
                                                                        adaptive_subsect_size,
                                                                        min_pts)    
    
    
    
    # segundo intento, ¿haciendo ventanas más pequeñas de búsqueda?
    if (retval==False):
        if (adaptive_sect_size == SECTION_HEIGHT)and(adaptive_subsect_size == SUBSECTION_HEIGHT): 
            #adapto threshold
            meangrad = np.mean(mrs.normalize_image_float(ref_gradmax, 0, 1))
            [f5_0, f5_90] = getHaralickHomogeneity(ref_img_gray)
            
            reduction_perc = meangrad + ((f5_0 + f5_90) / 2 )
            adaptive_global_thr = adaptive_global_thr * reduction_perc
            
            if adaptive_global_thr < 10: #CASO EXTREMO
                
                # print(len(np.where(ref_gradmax !=0 )[0]))
                adaptive_global_thr=5
                adaptive_subsect_size  = SUBSECTION_HEIGHT / 2
                adaptive_sect_size = SECTION_HEIGHT /2
                # a=1
            
            # vuelvo a calcular la imagen gradmax pero con un nuevo threshold
            gradmax[:,:,0] = mrs.getGradMaxImgJIT(ref_color_image[:,:,0], adaptive_global_thr)
            gradmax[:,:,1] = mrs.getGradMaxImgJIT(ref_color_image[:,:,1], adaptive_global_thr)
            gradmax[:,:,2] = mrs.getGradMaxImgJIT(ref_color_image[:,:,2], adaptive_global_thr)
            ref_gradmax = mrs.rgb_to_grayscale(gradmax)
            
            #calculo puntos
            global_max_idx, depths, num_points, retval = getStrongestPixels2025(ref_img_gray,
                                                                                canny_img,
                                                                                ref_gradmax,
                                                                                dpth,
                                                                                height,
                                                                                width, 
                                                                                adaptive_sect_size,
                                                                                adaptive_subsect_size,
                                                                                min_pts)    
            
            if (retval==False):
                skip_frame = True
        
        else:
            #si entro acá es porque bajé los valores y los debo subit de vuelta
            adaptive_subsect_size  = SUBSECTION_HEIGHT
            adaptive_sect_size = SECTION_HEIGHT
            
            #calculo puntos
            global_max_idx, depths, num_points, retval = getStrongestPixels2025(ref_img_gray,
                                                                                canny_img,
                                                                                ref_gradmax,
                                                                                dpth,
                                                                                height,
                                                                                width, 
                                                                                adaptive_sect_size,
                                                                                adaptive_subsect_size,
                                                                                min_pts)    
            
            if (retval==False ):
                #adapto threshold
                meangrad = np.mean(mrs.normalize_image_float(ref_gradmax, 0, 1))
                [f5_0, f5_90] = getHaralickHomogeneity(ref_img_gray)
                
                reduction_perc = meangrad + ((f5_0 + f5_90) / 2 )
                adaptive_global_thr = adaptive_global_thr * reduction_perc
                adaptive_global_thr = np.floor(adaptive_global_thr/10)*10 # aproximo al anterior múltiplo de 10
                
                if adaptive_global_thr < 10: #caso extremo
                    adaptive_global_thr=5
                    # print(len(np.where(ref_gradmax !=0 )[0]))
                    adaptive_subsect_size  = SUBSECTION_HEIGHT / 2
                    adaptive_sect_size = SECTION_HEIGHT /2
                    
                # vuelvo a calcular la imagen gradmax pero con un nuevo threshold
                gradmax[:,:,0] = mrs.getGradMaxImgJIT(ref_color_image[:,:,0], adaptive_global_thr)
                gradmax[:,:,1] = mrs.getGradMaxImgJIT(ref_color_image[:,:,1], adaptive_global_thr)
                gradmax[:,:,2] = mrs.getGradMaxImgJIT(ref_color_image[:,:,2], adaptive_global_thr)
                ref_gradmax = mrs.rgb_to_grayscale(gradmax)
                
                #calculo puntos
                global_max_idx, depths, num_points, retval = getStrongestPixels2025(ref_img_gray,
                                                                                    canny_img,
                                                                                    ref_gradmax,
                                                                                    dpth,
                                                                                    height,
                                                                                    width, 
                                                                                    adaptive_sect_size,
                                                                                    adaptive_subsect_size,
                                                                                    min_pts)    
                               
                if (retval==False):
                    skip_frame = True
    
    # Pruebo extrayendo los 3 mejores puntos en vez de 2 por subsección
    if skip_frame == True:
        # print("Extrayendo 3")
        #calculo puntos sin restriccion de sre ni lre
        global_max_idx, depths, num_points, retval = getStrongestPixels2025(ref_img_gray,
                                                                            canny_img,
                                                                            ref_gradmax,
                                                                            dpth,
                                                                            height,
                                                                            width, 
                                                                            adaptive_sect_size,
                                                                            adaptive_subsect_size,
                                                                            min_pts, pts_per_block=3) 
        if (retval==False):
            skip_frame = True
            # print("skipping frame")
        else:
            skip_frame = False
            
    if skip_frame == True:
        # print("Ultimo recurso")
        #calculo puntos sin restriccion de sre ni lre
        global_max_idx, depths, num_points, retval = getStrongestPixels(    ref_gradmax,
                                                                            dpth,
                                                                            height,
                                                                            width, 
                                                                            adaptive_sect_size,
                                                                            adaptive_subsect_size,
                                                                            min_pts) 
        if (retval==False):
            skip_frame = True
            # print("skipping frame")
        else:
            skip_frame = False
                
            
    if skip_frame ==False :    
        a=1
        plot_gray = np.zeros((height, width, 3), dtype = np.uint8) #solo para debug
        plot_gray[:,:,0] = ref_img_gray
        plot_gray[:,:,1] = ref_img_gray
        plot_gray[:,:,2] = ref_img_gray
        circles = plot_gray
        for coords in global_max_idx:     
            cv2.circle(circles, (coords[0],coords[1]), 1, (0,255,0), 2)   
        
        
        
        
        
        # sobel_x = cv2.Sobel(ref_img_gray, cv2.CV_64F, 1, 0, ksize=5)
        # sobel_y = cv2.Sobel(ref_img_gray, cv2.CV_64F, 0, 1, ksize=5)
        # edges = cv2.magnitude(sobel_x, sobel_y)
        # sobel_edges = cv2.convertScaleAbs(edges)
        
        
        # edges = cv2.Laplacian(ref_img_gray, cv2.CV_64F)
        # laplacian_edges = cv2.convertScaleAbs(edges)
        
        
        
        # # cv2.imshow("img", ref_color_image)
        # # cv2.imshow('Maximum Gradients ' + title, ref_gradmax)
        # cv2.imshow('Selected Pixels ' + title, circles)
        # # cv2.imshow('Canny Image ' + title, canny_img)
        # # cv2.imshow('Gray Image ' + title, ref_img_gray)
        
        # # cv2.imshow('sobel edges ' + title, sobel_edges)
        # # cv2.imshow('laplacian_edges ' + title, laplacian_edges)
        
        # cv2.waitKey(1)
    else:
        print("skipping frame")
        plot_gray = np.zeros((height, width, 3), dtype = np.uint8) #solo para debug
        plot_gray[:,:,0] = ref_img_gray
        plot_gray[:,:,1] = ref_img_gray
        plot_gray[:,:,2] = ref_img_gray
        circles = plot_gray
    
    return [adaptive_global_thr, adaptive_sect_size, adaptive_subsect_size, global_max_idx, depths, num_points, skip_frame]   
    # return [adaptive_global_thr, adaptive_sect_size, adaptive_subsect_size, global_max_idx, depths, num_points, skip_frame,ref_gradmax, circles]   





























