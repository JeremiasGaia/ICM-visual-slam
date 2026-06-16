#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 31 18:25:55 2024

@author: jeremias
"""

import pyrealsense2 as rs
import numpy as np
import cv2
from numba import jit, njit


@jit(nopython=True, parallel=True, cache=True)
def getBestPixels(gradmax_img, reference_in_range_depth, scale):
    alto, ancho = gradmax_img.shape
    common_indices = []
    d_ref = []
    
    for y in range(alto):
        for x in range(ancho):
            if gradmax_img[y, x] != 0 and reference_in_range_depth[y, x] != 0:
                common_indices.append((y, x))
                d_ref.append(reference_in_range_depth[y, x] * scale)
    
    if len(d_ref) == 0:
        return np.zeros((0, 2), dtype=np.int16), np.zeros(0, dtype=np.float64), False
    
    pix_ref = np.empty((len(common_indices), 2), dtype=np.int16)
    for i, (y, x) in enumerate(common_indices):
        pix_ref[i, 0] = y
        pix_ref[i, 1] = x

    d_ref = np.array(d_ref, dtype=np.float64)
    
    indices = np.argsort(d_ref)[::-1]
    # indices = np.flip(indices)
    coordinates = pix_ref[indices]
    depths = d_ref[indices]
    
    
    # coordinates, depths = SortByDepth(pix_ref, d_ref)
    
    return coordinates, depths, True

@njit(cache=True)
def getInRangeImage(input_img):
    """
    Visualizar los puntos mayores a 1mts y menores a 4 mts
    La relación entre el valor de la ref_depth_image y la distancia es
    ref_depth_image * 0.0010000000474974513, que es 1000 es aprox igual a 1 mts
    entonces filtro
    """
    in_range_depth = np.zeros_like(input_img)
    for i in range(input_img.shape[0]):
        for j in range(input_img.shape[1]):
            if 1000 < input_img[i, j] < 4500:
                in_range_depth[i, j] = input_img[i, j]
    return in_range_depth


def RealsenseCamInit(width,height,fps):
    # Configure depth and color streams
    pipeline = rs.pipeline()
    config = rs.config()
    
    # Get device product line for setting a supporting resolution
    pipeline_wrapper = rs.pipeline_wrapper(pipeline)
    pipeline_profile = config.resolve(pipeline_wrapper)
    device = pipeline_profile.get_device()
    device_product_line = str(device.get_info(rs.camera_info.product_line))
    
    found_rgb = False
    for s in device.sensors:
        if s.get_info(rs.camera_info.name) == 'RGB Camera':
            found_rgb = True
            break
    if not found_rgb:
        print("The demo requires Depth camera with Color sensor")
        exit(0)
    
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    # Start streaming
    cfg = pipeline.start(config)
    profile = cfg.get_stream(rs.stream.color) # Fetch stream profile for depth stream
    intr = profile.as_video_stream_profile().get_intrinsics() # Downcast to video_stream_profile and fetch intrinsics
    
    # Getting the depth sensor's depth scale (see rs-align example for explanation)
    depth_sensor = cfg.get_device().first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()
    # print("Depth Scale is: " , depth_scale)
    
    # Create an align object
    # rs.align allows us to perform alignment of depth frames to others frames
    # The "align_to" is the stream type to which we plan to align depth frames.
    align_to = rs.stream.color
    align = rs.align(align_to)
    
    c_width = intr.width
    c_height = intr.height
    fx = intr.fx
    fy = intr.fy
    cx = intr.ppx
    cy = intr.ppy
    
    
    return pipeline, align , depth_scale, c_width, c_height, fx, fy, cx, cy


def getDepthandColorFrames(cam_pipeline, align_obj):
    
    # ret=0
    # Get frameset of color and depth
    frames = cam_pipeline.wait_for_frames()
      
    # Align the depth frame to color frame
    aligned_frames = align_obj.process(frames)

    # Get aligned frames
    depth_frame = aligned_frames.get_depth_frame() # depth_frame is a 640x480 depth image
    color_frame = aligned_frames.get_color_frame()
    
    # Validate that both frames are valid
    if not depth_frame or not color_frame:
        
        ref_depth_image = 0 
        ref_color_image = 0
        ret = False
    else:
        
        ref_depth_image = np.asanyarray(depth_frame.get_data())
        ref_color_image = np.asanyarray(color_frame.get_data())
        ret = True
    
    return ref_depth_image , ref_color_image, aligned_frames, ret



def getDepthValue(aligned_frames,x,y):
    dpt_frame = aligned_frames.get_depth_frame().as_depth_frame()
    #se ponen x e y al revés porque el mapa de profundidad de realsense es con width, height 
    # y en python los leo al reves: height, width
    return dpt_frame.get_distance(y,x)



@jit(nopython=True, cache=True)
def get_block(image, x, y, block_size):
    # Calculate half block size
    half_block = block_size // 2
    
    # Get the shape of the image
    height, width = image.shape[:2]
    
    # Calculate the start and end indices
    x_start = max(x - half_block, 0)
    x_end = min(x + half_block + 1, height)
    y_start = max(y - half_block, 0)
    y_end = min(y + half_block + 1, width)
    
    # Extract the block
    
    block = image[x_start:x_end, y_start:y_end]
    return block

@jit(nopython=True, cache=True)
def gradientMagnitude(input_img):
    kernel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    kernel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

    grad_x = np.zeros_like(input_img, dtype=np.float32)
    grad_y = np.zeros_like(input_img, dtype=np.float32)
    grad_mag = np.zeros_like(input_img, dtype=np.float32)

    alto, ancho = input_img.shape

    for y in range(1, alto - 1):
        for x in range(1, ancho - 1):
            sum_x = 0.0
            sum_y = 0.0
            for ky in range(-1, 2):
                for kx in range(-1, 2):
                    sum_x += input_img[y + ky, x + kx] * kernel_x[ky + 1, kx + 1]
                    sum_y += input_img[y + ky, x + kx] * kernel_y[ky + 1, kx + 1]
            grad_x[y, x] = sum_x
            grad_y[y, x] = sum_y
            grad_mag[y, x] = np.sqrt(sum_x**2 + sum_y**2)

    return grad_mag

@jit(nopython=True, cache=True)
def normalize_image(img, min_val, max_val):
    norm_img = np.zeros_like(img, dtype=np.uint8)
    min_img = np.min(img)
    max_img = np.max(img)
    
    scale = (max_val - min_val) / (max_img - min_img)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            norm_img[y, x] = min_val + (img[y, x] - min_img) * scale

    return norm_img

@jit(nopython=True, cache=True)
def normalize_image_float(img, min_val, max_val):
    norm_img = np.zeros_like(img, dtype=np.float64)
    min_img = np.min(img)
    max_img = np.max(img)
    
    scale = (max_val - min_val) / (max_img - min_img)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            norm_img[y, x] = min_val + (img[y, x] - min_img) * scale

    return norm_img

@jit(nopython=True, cache=True)
def threshold_image(img, threshold, max_value):
    thresh_img = np.zeros_like(img, dtype=np.uint8)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            if img[y, x] > threshold:
                thresh_img[y, x] = img[y, x]
            else:
                thresh_img[y, x] = 0

    return thresh_img

@jit(nopython=True, cache=True)
def maxGradUpDowjit(grad_img):
    alto, ancho = grad_img.shape
    maxgradImg = np.zeros(grad_img.shape, dtype=np.uint8)
    
    for y in range(1, alto - 1):
        for x in range(ancho):
            superior_comparison = max(grad_img[y, x], grad_img[y - 1, x])
            maxgrad = max(superior_comparison, grad_img[y + 1, x])
            maxgradImg[y, x] = maxgrad
    
    return maxgradImg

@jit(nopython=True, cache=True)
def maxGradLeftRightJIT(grad_img):
    alto, ancho = grad_img.shape
    maxgradImg = np.zeros(grad_img.shape, dtype=np.uint8)
    
    for y in range(alto):
        for x in range(1, ancho - 1):
            left_comparison = max(grad_img[y, x], grad_img[y, x - 1])
            maxgrad = max(left_comparison, grad_img[y, x + 1])
            maxgradImg[y, x] = maxgrad
    
    return maxgradImg

@jit(nopython=True, cache=True)
def erode_image(img, kernel_size=3):
    pad_size = kernel_size // 2
    alto, ancho = img.shape
    padded_img = np.full((alto + 2 * pad_size, ancho + 2 * pad_size), 255, dtype=np.uint8)
    padded_img[pad_size:pad_size + alto, pad_size:pad_size + ancho] = img
    
    eroded_img = np.zeros_like(img, dtype=np.uint8)
    
    for y in range(alto):
        for x in range(ancho):
            min_val = 255
            for ky in range(kernel_size):
                for kx in range(kernel_size):
                    pixel = padded_img[y + ky, x + kx]
                    if pixel < min_val:
                        min_val = pixel
            eroded_img[y, x] = min_val
    
    return eroded_img

@njit(cache=True)
def getGradMaxImgJIT(input_img, threshold):
    gradient_img = gradientMagnitude(input_img)
    norm_gradient_img = normalize_image(gradient_img, 0, 255)
    gradient_img = threshold_image(norm_gradient_img, threshold, np.max(norm_gradient_img))
    maxGrad_ud = maxGradUpDowjit(gradient_img)
    maxGrad_lr = maxGradLeftRightJIT(maxGrad_ud)
    eroded_img = erode_image(maxGrad_lr)
    return eroded_img


@jit(nopython=True, cache=True)
def process_frame(d_image, gmax):
        
    # filtro para obtener solamente los valores que se corresponden con la imagen gradmax
    # Y luego si el valor de profundidad es cero, entonces le asigno el valor promedio de una ventana de tamaño w_size
    
    w_size = 50
    idxs = np.where(gmax != 0)
    p_gmax=d_image.copy()
    for j in range(len(idxs[0])):
        x= idxs[0][j]
        y= idxs[1][j]
        
        if(d_image[x,y]==0):
            blk = get_block(d_image, x, y, w_size)
            if blk.size !=0:
                # p_gmax[x,y] = np.mean(blk[blk!=0])
                p_gmax[x,y] = np.mean(blk)
    return p_gmax



@jit(nopython=True,parallel=True)
def rgb_to_grayscale(rgb_image):
    # Obtener las dimensiones de la imagen
    alto, ancho, _ = rgb_image.shape
    
    # Crear una imagen en escala de grises con el mismo alto y ancho
    gray_image = np.empty((alto, ancho), dtype=np.uint8)
    
    # Aplicar la fórmula de luminosidad ponderada
    for y in range(alto):
        for x in range(ancho):
            r = rgb_image[y, x, 0]
            g = rgb_image[y, x, 1]
            b = rgb_image[y, x, 2]
            gray_image[y, x] = 0.299 * r + 0.587 * g + 0.114 * b
    
    return gray_image


























