#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug 22 12:12:47 2024

@author: jeremias
"""

import cv2
import numpy as np
from numba import jit, njit


def ratio_test(matches, ratio=0.75):
    """Aplica el ratio test de Lowe para filtrar matches débiles."""
    good_matches = []
    for m, n in matches:
        if m.distance < ratio * n.distance:
            good_matches.append(m)
    return good_matches



def symmetry_test(matches1, matches2):
    """Aplica la prueba de simetría para filtrar matches no simétricos."""
    sym_matches = []
    for match1 in matches1:
        for match2 in matches2:
            if match1.queryIdx == match2.trainIdx and match2.queryIdx == match1.trainIdx:
                sym_matches.append(cv2.DMatch(match1.queryIdx, match1.trainIdx, match1.distance))
                break
    return sym_matches


def robust_matching(img1, img2, orb, ratio=0.75, show_matches= False):
    # Paso 1: Detectar características y descriptores con ORB
    
    keypoints1, descriptors1 = orb.detectAndCompute(img1, None)
    keypoints2, descriptors2 = orb.detectAndCompute(img2, None)

    # Paso 2: Realizar el matching inicial con BFMatcher
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    
    matches1 = bf.knnMatch(descriptors1, descriptors2, k=2)
    matches2 = bf.knnMatch(descriptors2, descriptors1, k=2)

    # Paso 3: Aplicar el ratio test
    good_matches1 = ratio_test(matches1, ratio)
    good_matches2 = ratio_test(matches2, ratio)

    # Paso 4: Aplicar la prueba de simetría
    robust_matches = symmetry_test(good_matches1, good_matches2)
    
    if show_matches:
       
       img_matches = cv2.drawMatches(img1, keypoints1, img2, keypoints2, robust_matches, None)
       
       for match in robust_matches:
           pt1 = tuple(np.round(keypoints1[match.queryIdx].pt).astype(int))
           pt2 = tuple(np.round(keypoints2[match.trainIdx].pt).astype(int))
           
           # Dibujar la leyenda con la posición del píxel
           cv2.putText(img_matches, f'{pt1}', (pt1[0], pt1[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
           cv2.putText(img_matches, f'{pt2}', (pt2[0] + img1.shape[1], pt2[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

       cv2.imshow('Robust Matches', img_matches)
       cv2.waitKey(1)
    # Extraer los puntos correspondientes en ambas imágenes
    points1 = np.float32([keypoints1[m.queryIdx].pt for m in robust_matches]).reshape(-1, 1, 2)
    points2 = np.float32([keypoints2[m.trainIdx].pt for m in robust_matches]).reshape(-1, 1, 2)
    
    return points1,points2

def robust_matchingV2(img1, img2, orb, ratio=0.75, show_matches= False):
    # Paso 1: Detectar características y descriptores con ORB
    
    keypoints1, descriptors1 = orb.detectAndCompute(img1, None)
    keypoints2, descriptors2 = orb.detectAndCompute(img2, None)

    # Paso 2: Realizar el matching inicial con BFMatcher
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    
    matches1 = bf.knnMatch(descriptors1, descriptors2, k=2)
    matches2 = bf.knnMatch(descriptors2, descriptors1, k=2)

    # Paso 3: Aplicar el ratio test
    good_matches1 = ratio_test(matches1, ratio)
    good_matches2 = ratio_test(matches2, ratio)

    # Paso 4: Aplicar la prueba de simetría
    robust_matches = symmetry_test(good_matches1, good_matches2)
    
    if show_matches:
       
       img_matches = cv2.drawMatches(img1, keypoints1, img2, keypoints2, robust_matches, None)
       
       # for match in robust_matches:
       #     pt1 = tuple(np.round(keypoints1[match.queryIdx].pt).astype(int))
       #     pt2 = tuple(np.round(keypoints2[match.trainIdx].pt).astype(int))
           
       #     # Dibujar la leyenda con la posición del píxel
       #     cv2.putText(img_matches, f'{pt1}', (pt1[0], pt1[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
       #     cv2.putText(img_matches, f'{pt2}', (pt2[0] + img1.shape[1], pt2[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

       cv2.imshow('Robust Matches', img_matches)
       cv2.waitKey(1)
    # Extraer los puntos correspondientes en ambas imágenes
    points1 = np.float32([keypoints1[m.queryIdx].pt for m in robust_matches]).reshape(-1, 1, 2)
    points2 = np.float32([keypoints2[m.trainIdx].pt for m in robust_matches]).reshape(-1, 1, 2)
    
    desc1 = np.float32([descriptors1[m.queryIdx] for m in robust_matches])
    desc2 = np.float32([descriptors2[m.trainIdx] for m in robust_matches])
    
    return points1,points2, desc1, desc2

def get_features(img1, img2, orb, show_kpts= False):
    # Paso 1: Detectar características y descriptores con ORB
    
    keypoints1, descriptors1 = orb.detectAndCompute(img1, None)
    keypoints2, descriptors2 = orb.detectAndCompute(img2, None)

    # Extraer los puntos correspondientes en ambas imágenes
    points1 = np.float32([m.pt for m in keypoints1]).reshape(-1, 1, 2)
    points2 = np.float32([m.pt for m in keypoints2]).reshape(-1, 1, 2)
    
    if show_kpts:
       
       img_matches = cv2.drawKeypoints(img1, keypoints1, 0, (255,0,0))
       cv2.imshow('Keypoints KF', img_matches)
        
       img_matches2 = cv2.drawKeypoints(img2, keypoints2, 0, (255,0,0))
       cv2.imshow('Keypoints Current', img_matches2)
    
    
       cv2.waitKey(1)
    
    
    return points1,points2, descriptors1.astype('uint8'), descriptors2.astype('uint8')



def get_features_two_images(img1, img2, orb, show_kpts= False):
    # Paso 1: Detectar características y descriptores con ORB
    
    keypoints1, descriptors1 = orb.detectAndCompute(img1, None)
    keypoints2, descriptors2 = orb.detectAndCompute(img2, None)

    # Extraer los puntos correspondientes en ambas imágenes
    points1 = np.float32([m.pt for m in keypoints1]).reshape(-1, 1, 2)
    points2 = np.float32([m.pt for m in keypoints2]).reshape(-1, 1, 2)
    
    if show_kpts:
       
       img_matches = cv2.drawKeypoints(img1, keypoints1, 0, (255,0,0))
       cv2.imshow('Keypoints KF', img_matches)
        
       img_matches2 = cv2.drawKeypoints(img2, keypoints2, 0, (255,0,0))
       cv2.imshow('Keypoints Current', img_matches2)
    
    
       cv2.waitKey(1)
    
    
    return points1,points2, descriptors1.astype('uint8'), descriptors2.astype('uint8')

def get_features_one_image(img1, orb, show_kpts= False):
    # Paso 1: Detectar características y descriptores con ORB
    
    keypoints1, descriptors1 = orb.detectAndCompute(img1, None)

    # Extraer los puntos correspondientes en ambas imágenes
    points1 = np.float32([m.pt for m in keypoints1]).reshape(-1, 1, 2)
    
    # img_matches = cv2.drawKeypoints(img1, keypoints1, 0, (255,0,0))
    # cv2.imshow('Keypoints Current Frame', img_matches)
    
    return points1, descriptors1.astype('uint8')


def get_features_one_imageV2(img1, orb, show_kpts= False):
    # Paso 1: Detectar características y descriptores con ORB
    
    keypoints1, descriptors1 = orb.detectAndCompute(img1, None)
    
    
    return keypoints1, descriptors1






