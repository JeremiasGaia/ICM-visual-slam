#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Aug 27 10:52:19 2024

@author: jeremias
"""


import cv2  # Importar OpenCV para manejo de imágenes
import numpy as np
import matchesLib as mlib


class Frame:
    """
    Clase para representar un keyframe

    Atributos:
        img (numpy.ndarray): Imagen del keyframe.
        keypoints (list): Lista de keypoints detectados en la imagen.
    """

    def __init__(self, gray_image=None, depth_image = None , K = np.eye(3), inv_K= np.eye(3)):
        """
        Constructor

        Args:
            img (numpy.ndarray, opcional): Imagen inicial.
            keypoints (list, opcional): Lista inicial de keypoints.
        """
        self.gray_img = gray_image
        self.depth_img = depth_image
        self.height = gray_image.shape[0] #rows
        self.width  = gray_image.shape[1] #cols
        self.gray_pyramid = None
        self.depth_pyramid = None
        self.keypoints_pyramid = None
        self.descriptors_pyramid = None
        self.points_3d = None
        self.K  = K
        self.inv_K = inv_K
        self.fx = K[0,0]
        self.fy = K[1,1]
        self.cx = K[0,2]
        self.cy = K[1,2]
        self.pose = np.eye(4)
        
        self.pyramid_levels = 3
        self.pyramid_scale = 0.5
        self.pyramid_scales = [1.0, 0.5, 0.25, 0.125]

        self.max_features_array = np.array([500,200,100])
        # self.max_features_array = np.array([50,50,50])
        # Generar pirámide de imágenes
        
    def set_img(self, img):
        
        self.img = img

    def get_img(self):
        
        return self.img

    def createReferenceFramePyramid(self):
        
        orb_object = cv2.ORB_create(self.max_features_array[0])  
        # Generar pirámide de imágenes
        self.gray_pyramid = [self.gray_img]
        self.depth_pyramid = [self.depth_img]
        
        kpts,desc = mlib.get_features_one_image(self.gray_img, orb_object)
        
        self.keypoints_pyramid = [kpts]
        self.descriptors_pyramid = [desc]
        
        for i in range(1, self.pyramid_levels):
            # print("extracting: ", self.max_features_array[i])
            orb_object = cv2.ORB_create(self.max_features_array[i]) 
            self.gray_pyramid.append( cv2.resize(self.gray_pyramid[i - 1],  None, fx= self.pyramid_scale, fy=self.pyramid_scale))
            self.depth_pyramid.append(cv2.resize(self.depth_pyramid[i - 1], None, fx= self.pyramid_scale, fy=self.pyramid_scale))
                        
            kpts,desc = mlib.get_features_one_image(self.gray_pyramid[i], orb_object)
            
            self.keypoints_pyramid.append(kpts)
            self.descriptors_pyramid.append(desc)
            
        return
    
    def createCurrentFramePyramid(self):
        
        orb_object = cv2.ORB_create(self.max_features_array[0])  
        # Generar pirámide de imágenes
        self.gray_pyramid = [self.gray_img]
        
        kpts,desc = mlib.get_features_one_image(self.gray_img, orb_object)
        
        self.keypoints_pyramid = [kpts]
        self.descriptors_pyramid = [desc]
        
        for i in range(1, self.pyramid_levels):
            # print("extracting: ", self.max_features_array[i])
            orb_object = cv2.ORB_create(self.max_features_array[i]) 
            self.gray_pyramid.append( cv2.resize(self.gray_pyramid[i - 1],  None, fx= self.pyramid_scale, fy=self.pyramid_scale))
                                    
            kpts,desc = mlib.get_features_one_image(self.gray_pyramid[i], orb_object)
            
            self.keypoints_pyramid.append(kpts)
            self.descriptors_pyramid.append(desc)
            
        return
       
class FrameOpencvVersion:
    """
    Clase para representar un keyframe

    Atributos:
        img (numpy.ndarray): Imagen del keyframe.
        keypoints (list): Lista de keypoints detectados en la imagen.
    """

    def __init__(self, gray_image=None, depth_image = None , K = np.eye(3)):
        """
        Constructor

        Args:
            img (numpy.ndarray, opcional): Imagen inicial.
            keypoints (list, opcional): Lista inicial de keypoints.
        """
        self.gray_img = gray_image
        self.depth_img = depth_image
        self.height = gray_image.shape[0] #rows
        self.width  = gray_image.shape[1] #cols
        self.gray_pyramid = None
        self.depth_pyramid = None
        self.keypoints_pyramid = None
        self.descriptors_pyramid = None
        self.points_3d = None
        self.K  = None
        self.inv_K = None
        self.fx = K[0,0]
        self.fy = K[1,1]
        self.cx = K[0,2]
        self.cy = K[1,2]
        self.pose = np.eye(4)
        
        self.pyramid_levels = 3
        self.pyramid_scale = 0.5
        self.pyramid_scales = [1.0, 0.5, 0.25, 0.125]

        # self.max_features_array = np.array([1000,500,200])
        self.max_features_array = np.array([1000,1000,500])
        # self.max_features_array = np.array([5000,5000,5000])
        # self.max_features_array = np.array([100,100,100])
        
        # Generar pirámide de imágenes
        
    def set_img(self, img):
        
        self.img = img

    def get_img(self):
        
        return self.img

    def createReferenceFramePyramid(self):
        
        orb_object = cv2.ORB_create(self.max_features_array[0])  
        # Generar pirámide de imágenes
        scaled_K= np.array([[self.fx, 0      , self.cx], 
                            [0      , self.fy, self.cy], 
                            [0      , 0      ,  1]])
        self.K = [scaled_K]
        self.inv_K = [np.linalg.inv(scaled_K)]
        
        self.gray_pyramid = [self.gray_img]
        self.depth_pyramid = [self.depth_img]
        
        kpts,desc = mlib.get_features_one_imageV2(self.gray_img, orb_object)
        
        self.keypoints_pyramid = [kpts]
        self.descriptors_pyramid = [desc]
        
        for i in range(1, self.pyramid_levels):
            
            sc = self.pyramid_scales[i]
            scaled_K  = np.array([[self.fx * sc, 0           , self.cx * sc], 
                                [0              , self.fy * sc, self.cy * sc], 
                                [0              , 0           ,  1]])
            
            scaled_inv_K = np.linalg.inv(scaled_K)
            
            self.K.append(scaled_K)
            self.inv_K.append(scaled_inv_K)
            
            # print("extracting: ", self.max_features_array[i])
            orb_object = cv2.ORB_create(self.max_features_array[i]) 
            self.gray_pyramid.append( cv2.resize(self.gray_pyramid[i - 1],  None, fx= self.pyramid_scale, fy=self.pyramid_scale))
            self.depth_pyramid.append(cv2.resize(self.depth_pyramid[i - 1], None, fx= self.pyramid_scale, fy=self.pyramid_scale))
                        
            kpts,desc = mlib.get_features_one_imageV2(self.gray_pyramid[i], orb_object)
            
            self.keypoints_pyramid.append(kpts)
            self.descriptors_pyramid.append(desc)
            
        return
    
    def createCurrentFramePyramid(self):
        
        orb_object = cv2.ORB_create(self.max_features_array[0])  
        # Generar pirámide de imágenes
        self.gray_pyramid = [self.gray_img]
        
        kpts,desc = mlib.get_features_one_imageV2(self.gray_img, orb_object)
        
        self.keypoints_pyramid = [kpts]
        self.descriptors_pyramid = [desc]
        
        for i in range(1, self.pyramid_levels):
            # print("extracting: ", self.max_features_array[i])
            orb_object = cv2.ORB_create(self.max_features_array[i]) 
            self.gray_pyramid.append( cv2.resize(self.gray_pyramid[i - 1],  None, fx= self.pyramid_scale, fy=self.pyramid_scale))
                                    
            kpts,desc = mlib.get_features_one_imageV2(self.gray_pyramid[i], orb_object)
            
            self.keypoints_pyramid.append(kpts)
            self.descriptors_pyramid.append(desc)
            
        return
       
        
