#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Feb  9 16:08:27 2026

@author: jeremias
"""
import numpy as np
from numba import njit, types
from numba.typed import Dict, List

import cv2
import matplotlib.pyplot as plt
from collections import deque
from sklearn.utils.extmath import randomized_svd
import sys
import open3d as o3d



@njit
def to3D(px_ref_pyr,depth_ref, cx, cy, fx, fy):
    
    plotter = np.zeros((len(px_ref_pyr),3))
    point_ref=np.zeros(3)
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


# def img2WorldPoints(px, depths,  cx, cy, fx, fy, transform):
    
#     ctW= np.array([[1.0, 0.0, 0.0],
#                     [0.0, 0.0, 1.0],
#                     [0.0, 1.0, 0.0]])
   
#     t = transform[:3,3]
#     R = transform[:3,:3]
    
#     R_W  = ctW @ R @ ctW.T #ctW cam to world
#     t_W  = ctW @ t
    
#     pointCloud = to3D(px, depths, cx, cy, fx, fy)
    
#     pcloud_W = pointCloud @ R_W.T + t_W #la trasppuesta es por el tema de que hago vectorizada la operacion
#     retval = np.zeros(pcloud_W.shape)
    
    
#     retval[:,0] = pcloud_W[:,0]
#     retval[:,1] = pcloud_W[:,2]
#     retval[:,2] = -pcloud_W[:,1]
        
#     return retval

# @njit
def img2WorldPoints(px, depths,  cx, cy, fx, fy, transform):
    
    ctW= np.array([[1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0]])
   
    R = np.ascontiguousarray(transform[:3, :3])
    t = np.ascontiguousarray(transform[:3, 3])
    
    R_W  = ctW @ R @ ctW.T #ctW cam to world
    t_W  = ctW @ t
    
    pointCloud = to3D(px, depths, cx, cy, fx, fy)
    pcloud_W = pointCloud @ R_W.T + t_W #la trasppuesta es por el tema de que hago vectorizada la operacion
    retval = np.zeros(pcloud_W.shape)
    
    
    retval[:,0] = pcloud_W[:,0]
    retval[:,1] = pcloud_W[:,2]
    retval[:,2] = -pcloud_W[:,1]
        
    return retval

@njit
def img2WorldPoints2(px, depths,  cx, cy, fx, fy, transform):
    """
    es en esencia lo mismo que la img2WorldPoints
    PERO este filtra puntos lejanos
    """
    ctW= np.array([[1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0]])
   
    R = np.ascontiguousarray(transform[:3, :3])
    t = np.ascontiguousarray(transform[:3, 3])
    
    R_W  = ctW @ R @ ctW.T #ctW cam to world
    t_W  = ctW @ t
    
    # theta = 0.174533  # Convertimos 10 grados en radianes
    # Rx =  np.ascontiguousarray(np.array([ [1.0, 0.0, 0.0], [0.0, np.cos(theta), -np.sin(theta)], [0.0, np.sin(theta), np.cos(theta)] ] ))
    # pointCloud = ( to3D(px, depths, cx, cy, fx, fy) ) @ Rx.T
    pointCloud = to3D(px, depths, cx, cy, fx, fy)
    
    
    pcloud_thresh = (np.median(pointCloud[:,2]))
    f_pcloud = pointCloud[pointCloud[:, 2] < pcloud_thresh] #filter far away points
    pcloud_W = f_pcloud   @ R_W.T + t_W     #la trasppuesta es por el tema de que hago vectorizada la operacion NO CAMBIAR O SE JODE TODO
    
    retval = np.zeros(pcloud_W.shape)
    
    retval[:,0] = pcloud_W[:,0]
    retval[:,1] = pcloud_W[:,2]
    retval[:,2] = -pcloud_W[:,1]
        
    return retval

"""
código optimizado sin optimizacion de INIT
"""
# @njit
# def _hash_point(p, cell_size):
#     """Convierte una coordenada en un índice de celda"""
#     return (int(p[0] // cell_size), int(p[1] // cell_size), int(p[2] // cell_size))

# class SpatialHash:
#     def __init__(self, points, cell_size):
#         self.cell_size = cell_size
#         self.min_distance = 0.1
#         self.grid = Dict.empty(
#             key_type=types.UniTuple(types.int64, 3),
#             value_type=types.ListType(types.float64[:])
#         )
#         self.points = np.array(points, dtype=np.float64)
        
#         for p in self.points:
#             cell = _hash_point(p, self.cell_size)
#             if cell not in self.grid:
#                 self.grid[cell] = List.empty_list(types.float64[:])
#             self.grid[cell].append(p)
        
#         # self.filter_close_points()
    
#     def filter_close_points(self):
#         """Elimina puntos demasiado cercanos dentro de cada celda."""
#         for cell in list(self.grid.keys()):
#             filtered_points = List.empty_list(types.float64[:])
#             for p in self.grid[cell]:
#                 too_close = False
#                 for fp in filtered_points:
#                     dist = np.linalg.norm(p - fp)
#                     if dist < self.min_distance:
#                         too_close = True
#                         break
#                 if not too_close:
#                     filtered_points.append(p)
#             self.grid[cell] = filtered_points

#     @staticmethod
#     @njit
#     def nearest(grid, cell_size, pp):
#         """Busca el punto más cercano a 'pp' en la misma celda y vecinas."""
#         cell = _hash_point(pp, cell_size)
#         candidates = List.empty_list(types.float64[:])

#         for dx in [-1, 0, 1]:
#             for dy in [-1, 0, 1]:
#                 for dz in [-1, 0, 1]:
#                     neighbor_cell = (cell[0] + dx, cell[1] + dy, cell[2] + dz)
#                     if neighbor_cell in grid:
#                         for p in grid[neighbor_cell]:
#                             candidates.append(p)

#         if not candidates:
#             return np.array([-1.0, -1.0, -1.0], dtype=np.float64)
        
#         min_dist = float("inf")
#         nearest_point = candidates[0]
        
#         for p in candidates:
#             dist = (p[0] - pp[0])**2 + (p[1] - pp[1])**2 + (p[2] - pp[2])**2
#             if dist < min_dist:
#                 min_dist = dist
#                 nearest_point = p

#         return nearest_point
    
#     def get_all_points(self):
#         """Retorna una lista con todos los puntos almacenados en el Spatial Hash."""
#         all_points = []
#         for cell in self.grid.keys():
#             for p in self.grid[cell]:
#                 all_points.append(p)
#         return np.array(all_points)

"""
 código optimizado para creación de Hash y cálculos acelerados
"""
@njit
def _hash_point(p, cell_size):
    """Convierte una coordenada en un índice de celda asegurando compatibilidad con Numba."""
    x = np.int64(p[0] // cell_size)
    y = np.int64(p[1] // cell_size)
    z = np.int64(p[2] // cell_size)
    return (x, y, z)

@njit
def build_spatial_hash(points, cell_size, grid):
    """Construye la estructura de SpatialHash en un Dict compatible con Numba."""
    
    for p in points:
        cell = _hash_point(p, cell_size)
        cell = (np.int64(cell[0]), np.int64(cell[1]), np.int64(cell[2]))  # Asegurar tipo correcto

        if cell not in grid:
            grid[cell] = List.empty_list(types.float64[:])
        grid[cell].append(p)

    spatial_hash = Dict.empty(
        key_type=types.unicode_type, 
        value_type=types.float64
    )
    
    spatial_hash["cell_size"] = cell_size

    return grid, spatial_hash

@njit
def findNearestInHash(grid, cell_size, pp):
    """Busca el punto más cercano a 'pp' en la misma celda y vecinas."""
    cell = _hash_point(pp, cell_size)
    cell = (np.int64(cell[0]), np.int64(cell[1]), np.int64(cell[2]))  # Asegurar tipo correcto

    candidates = List.empty_list(types.float64[:])

    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            for dz in [-1, 0, 1]:
                neighbor_cell = (cell[0] + dx, cell[1] + dy, cell[2] + dz)
                neighbor_cell = (np.int64(neighbor_cell[0]), np.int64(neighbor_cell[1]), np.int64(neighbor_cell[2]))  # Asegurar tipo correcto
                
                if neighbor_cell in grid:
                    for p in grid[neighbor_cell]:
                        candidates.append(p)

    if not candidates:
        return np.array([-1.0, -1.0, -1.0], dtype=np.float64)
    
    min_dist = float("inf")
    nearest_point = candidates[0]
    
    for p in candidates:
        dist = (p[0] - pp[0])**2 + (p[1] - pp[1])**2 + (p[2] - pp[2])**2
        if dist < min_dist:
            min_dist = dist
            nearest_point = p

    return nearest_point


"""
    END código optimizado para creación de Hash y cálculos acelerados
"""
class PointCloudMAP:
    def __init__(self, max_size=0):
        """
        Inicializa la memoria de mapa
        """
        self.max_size = max_size
        self.total_points = 0
        
        if max_size != 0:
            self.clouds = deque(maxlen=max_size)  # Estructura FIFO con límite de tamaño
        else: 
            self.clouds = deque()
    
    def add_point_cloud(self, point_cloud):
        """
        Agrega una nueva nube de puntos al almacenamiento .
        
        :param point_cloud: Nube de puntos como un arreglo NumPy de tamaño (n, 3).
        """
        if point_cloud.shape[1] != 3:
            raise ValueError("La nube de puntos debe tener un tamaño (n, 3).")
        self.clouds.append(point_cloud)
        self.total_points = point_cloud.shape[0]  # Incrementar el contador
                
    def get_all_clouds(self):
        """
        Retorna todas las nubes de puntos almacenadas como un único arreglo NumPy.
        
        :return: Arreglo NumPy de tamaño (X, 3), donde X es el total de puntos acumulados.
        """
        if not self.clouds:
            return np.empty((0, 3))  # Retorna un arreglo vacío si no hay nubes almacenadas
        return np.vstack(self.clouds)
    
    def get_total_points(self):
        return self.total_points


@njit
def trackMapPoints(mapPts, T, height, width, cam_K):
    good_pts = 0
    visible_pts_mask = np.zeros(len(mapPts), dtype=np.uint8)

    ctW = np.array([[1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0]])

    R = np.ascontiguousarray(T[:3, :3])
    t = np.ascontiguousarray(T[:3, 3])

    R = ctW @ R @ ctW.T  
    t = ctW @ t

    for k in range(len(mapPts)):
        ptW = np.empty(3)
        ptW[0] = mapPts[k][0]
        ptW[1] = -mapPts[k][2]
        ptW[2] = mapPts[k][1]

        # Transformación a la nueva cámara
        pNewCam = R.T @ (ptW - t)

        # Verificar si el punto está delante de la cámara
        if pNewCam[2] < 0:
            continue

        # Proyección en la imagen
        pxR = cam_K @ pNewCam
        pxR[0] /= pxR[2]
        pxR[1] /= pxR[2]

        # Verificación de si está dentro de la imagen
        if 0 <= pxR[0] < width and 0 <= pxR[1] < height:
            good_pts += 1
            visible_pts_mask[k] = 1

    return good_pts, visible_pts_mask

@njit
def world2CurrentCam(mapPts, T):
    
    """
    devuelve los puntos visibles
    """
    retPts = np.zeros((len(mapPts),3))
    

    ctW = np.array([[1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0]])

    R = np.ascontiguousarray(T[:3, :3])
    t = np.ascontiguousarray(T[:3, 3])

    R = ctW @ R @ ctW.T  
    t = ctW @ t
    idx = 0
    for k in range(len(mapPts)):
        ptW = np.empty(3)
        ptW[0] = mapPts[k][0]
        ptW[1] = -mapPts[k][2]
        ptW[2] = mapPts[k][1]

        # Transformación a la nueva cámara
        pNewCam = R.T @ (ptW - t)

        # Verificar si el punto está delante de la cámara
        if pNewCam[2] < 0:
            continue
        
        retPts[idx,:]= pNewCam
        idx+=1 
        
    return retPts[:idx]


"""
original FUNCIONAL pero sin JIT
"""
# def getMapPointCandidates(curr_pts, q_points, needed_pts, mp_grid, cell_sz, tracked_pts_mask):
    
#     StopIterating = False
#     candidateIdx = 0
#     goodIdx = 0
#     error_val = np.array([-1.0, -1.0, -1.0]) # condicion con spatial hash optimizado para un punto que no encuentra cercano
#     pointsToAdd_aux = np.zeros((len(q_points),3))
#     candidatePts = np.zeros( ( needed_pts + 2 ,3) )
#     pointsToAdd_dist = np.ones(len(q_points))    
    
    
#     for lm in range( len(q_points) ):
#         pt = q_points[lm]    
#         nearest_pt = findNearestInHash(mp_grid, cell_sz, pt)
        
        
#         if np.all(nearest_pt == error_val ):
#             # En este caso, lo que queremos son los puntos que maximizan la distancia al mapa, 
#             # con lo cual si no los encuentra en la grilla, mejor
#             candidatePts[candidateIdx,:] = pt
#             candidateIdx +=1
            
#             if candidateIdx == needed_pts : 
#                 StopIterating = True
#                 break
            
#         else:
                            
#             indice = np.where((curr_pts == nearest_pt).all(axis=1))[0]
          
#             # si se encontró el punto en el array y además es visible 
#             # entonces lo guardo junto con su distancia
#             if indice.size > 0 and tracked_pts_mask[indice[0]]:
#                 dist = ((nearest_pt[0] - pt[0])**2 + (nearest_pt[1] - pt[1])**2 + (nearest_pt[2] - pt[2])**2)**(0.5)
#                 pointsToAdd_aux[goodIdx,:] = pt
#                 pointsToAdd_dist[goodIdx] = dist
#                 goodIdx +=1
    
#     if StopIterating:
#         candidates = candidatePts[:candidateIdx]
        
#     else:
        
#         other_candidates = pointsToAdd_aux[:goodIdx]
#         other_candidates_dist = pointsToAdd_dist[:goodIdx]
#         indices_may_a_men = np.flip( np.argsort(other_candidates_dist) )# Ordeno del mas lejano al mas cercano
        
#         pointsToAd = other_candidates[indices_may_a_men] #agrego los n del medio 
        
        
#         if (candidateIdx != 0):
#             candidates = np.vstack(( pointsToAd[: (needed_pts - candidateIdx)] , candidatePts[:candidateIdx] ))
#         else:
#             candidates = pointsToAd[:needed_pts]
            
            
#     return candidates

@njit(cache=True)
def getMapPointCandidates(curr_pts, q_points, needed_pts, mp_grid, cell_sz, tracked_pts_mask):
    StopIterating = False
    candidateIdx = 0
    goodIdx = 0
    error_val = np.array([-1.0, -1.0, -1.0])
    pointsToAdd_aux = np.zeros((len(q_points), 3))
    candidatePts = np.zeros((needed_pts, 3))  # Ajustado para evitar tamaño dinámico
    pointsToAdd_dist = np.ones(len(q_points))
    
    for lm in range(len(q_points)):
        pt = q_points[lm]
        nearest_pt = findNearestInHash(mp_grid, cell_sz, pt)
        
        if np.all(nearest_pt == error_val):
            if candidateIdx < needed_pts:
                candidatePts[candidateIdx, :] = pt
                candidateIdx += 1
                if candidateIdx == needed_pts:
                    StopIterating = True
                    break
        else:
            for i in range(curr_pts.shape[0]):  # Reemplazo de np.where para compatibilidad
                if np.all(curr_pts[i] == nearest_pt):
                    indice = i
                    break
            else:
                indice = -1
            
            if indice != -1 and tracked_pts_mask[indice]:
                dist = np.sqrt((nearest_pt[0] - pt[0])**2 + (nearest_pt[1] - pt[1])**2 + (nearest_pt[2] - pt[2])**2)
                pointsToAdd_aux[goodIdx, :] = pt
                pointsToAdd_dist[goodIdx] = dist
                goodIdx += 1
    
    if StopIterating:
        return candidatePts[:candidateIdx]
    
    other_candidates = pointsToAdd_aux[:goodIdx]
    other_candidates_dist = pointsToAdd_dist[:goodIdx]
    
    indices_may_a_men = np.argsort(-other_candidates_dist)  # Evito np.flip para compatibilidad
    pointsToAd = other_candidates[indices_may_a_men]
    
    if candidateIdx > 0:
        final_candidates = np.vstack((pointsToAd[:needed_pts - candidateIdx], candidatePts[:candidateIdx]))
    else:
        final_candidates = pointsToAd[:needed_pts]
    
    return final_candidates



def fit_line_3d(points):
    """
    Encuentra la mejor línea en el espacio 3D que se ajusta a los puntos dados.

    :param points: np.array de forma (N,3) con los puntos en 3D
    :return: punto medio y dirección de la línea
    """
    # Calcular el centroide
    centroid = np.mean(points, axis=0)

    # Aplicar SVD para encontrar la dirección principal
    U_random, s_random, Vt_random = randomized_svd((points - centroid), n_components=2)
    direction = Vt_random[0]  # Primera componente principal

    return centroid, direction

def compute_equation_and_angle(centroid, direction):
    """
    Calcula la ecuación de la línea y el ángulo con respecto al plano XY.

    :param centroid: punto medio de la nube de puntos
    :param direction: dirección de la línea ajustada
    """
    # Ecuaciones paramétricas de la línea
    # print("\nEcuación paramétrica de la línea:")
    # print(f"x = {centroid[0]:.3f} + t * {direction[0]:.3f}")
    # print(f"y = {centroid[1]:.3f} + t * {direction[1]:.3f}")
    # print(f"z = {centroid[2]:.3f} + t * {direction[2]:.3f}")

    # Calcular el ángulo con respecto al plano XY
    vector_xy = np.array([direction[0], direction[1], 0])  # Proyección en XY
    norm_xy = np.linalg.norm(vector_xy)
    norm_direction = np.linalg.norm(direction)

    if norm_xy > 0:
        cos_theta = np.dot(direction, vector_xy) / (norm_direction * norm_xy)
        angle = np.arccos(cos_theta) * 180 / np.pi  # Convertir a grados
    else:
        angle = 90.0  # Dirección totalmente perpendicular al plano XY

    print(f"\nÁngulo con respecto al plano XY: {angle:.3f} grados")
    
    return angle















def mapHandler(*args):
    
    n_pointsToAdd = 0
    
    if len(args)==8:
        (globalMap,
        localMap, 
        current_KF,
        cam_calib, 
        systTransform,
        pix,
        dpth,
        firstItFlag) = args
        
    else:
        (globalMap,
        localMap, 
        current_KF,
        TrackedPtsMask,
        cam_calib, 
        systTransform,
        pix,
        dpth,
        firstItFlag,
        localMapWCHash,
        localMapWCGrid,
        create_kf) = args
        
        """
        localMapWCHash = Local map in world coordinates hash
        """
        
        
        # Si entré por acá es porque debo "reponer" puntos en el mapa
        n_pointsToAdd=len(np.where(TrackedPtsMask==0)[0]) #number of points to add
 
    fx = cam_calib[0,0]
    fy = cam_calib[1,1]
    
    cx = cam_calib[0,2]
    cy = cam_calib[1,2]
    
    # aa = img2WorldPoints2(pix, dpth,  cx, cy, fx, fy, systTransform)
    
    new_world_pts = np.unique( img2WorldPoints2(pix, dpth,  cx, cy, fx, fy, systTransform), axis=0)
    # _pts = np.unique( img2WorldPoints(pix, dpth,  cx, cy, fx, fy, systTransform), axis=0)
  
    
    
    """
    # agrego 20 cm a la grilla para evitar que durante la optimización 
    # los puntos que se mueven al probar distinatas configuraciones queden fuera de la grilla y produzcan error
    """
    plus = 0.2 
        
    
    if firstItFlag:
        
        globalMap.add_point_cloud(new_world_pts)
        localMap.add_point_cloud(new_world_pts)
        current_KF.add_point_cloud(new_world_pts) # Este solo retiene el último KF
                
        vol = (np.abs(np.max(new_world_pts[:,0]) - np.min(new_world_pts[:,0])) + plus ) * (np.abs(np.max(new_world_pts[:,1]) - np.min(new_world_pts[:,1]))+ plus) * (np.abs(np.max(new_world_pts[:,2]) - np.min(new_world_pts[:,2]))+ plus )
        nmbr   = len(new_world_pts)
        cell_size = (vol/nmbr)**(1/3)
        
        
        # spatial hash map representation
        # empty_grid = Dict.empty( key_type=types.UniTuple(types.int64, 3), value_type=types.ListType(types.float64[:]))
        spH_gridWC, spH_localMapWCRep = build_spatial_hash(new_world_pts, cell_size, Dict.empty( key_type=types.UniTuple(types.int64, 3), value_type=types.ListType(types.float64[:])) )
        
        newPtsCamCoord = world2CurrentCam(new_world_pts, systTransform)
        
        vol = (np.abs(np.max(newPtsCamCoord[:,0]) - np.min(newPtsCamCoord[:,0])) + plus ) * (np.abs(np.max(newPtsCamCoord[:,1]) - np.min(newPtsCamCoord[:,1]))+ plus) * (np.abs(np.max(newPtsCamCoord[:,2]) - np.min(newPtsCamCoord[:,2]))+ plus )
        nmbr   = len(newPtsCamCoord)
        cell_size = (vol/nmbr)**(1/3)
        
        # spH_localMapCamCoords = SpatialHash(newPtsCamCoord, cell_size)
        spH_localMapCC_grid, spH_localMapCamCoords = build_spatial_hash(newPtsCamCoord, cell_size, Dict.empty( key_type=types.UniTuple(types.int64, 3), value_type=types.ListType(types.float64[:])) )
        
    
    elif(n_pointsToAdd > 0):
        
        map_pts = localMap.get_all_clouds()
        
        global_add = getMapPointCandidates(map_pts, new_world_pts, n_pointsToAdd, localMapWCGrid, localMapWCHash["cell_size"] , TrackedPtsMask)
            
        local_add = np.vstack((map_pts[TrackedPtsMask == 1], global_add)) # al mapa local van los visibles más los nuevos
        
        if create_kf:
            # globalMap.add_point_cloud(global_add)
            axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0])
            pcd_red   = o3d.geometry.PointCloud()
            pcd_green = o3d.geometry.PointCloud()
            
            # Puntos de la nube roja
            points_red = current_KF.get_all_clouds()
            pcd_red.points = o3d.utility.Vector3dVector(points_red)
            pcd_red.paint_uniform_color([1.0, 0.0, 0.0])  # Rojo
            
            # Puntos de la nube verde (desplazada)
            points_green = new_world_pts
            pcd_green.points = o3d.utility.Vector3dVector(points_green)
            pcd_green.paint_uniform_color([0.0, 1.0, 0.0])  # Verde
            
            # Visualizar ambas en el mismo ploteo
            o3d.visualization.draw_geometries([pcd_red, pcd_green, axis])
            
            globalMap.add_point_cloud(new_world_pts)  # Este es incremental
            current_KF.add_point_cloud(new_world_pts) # Este solo retiene el último KF
            
        localMap.add_point_cloud(local_add)
        
        vol = (np.abs(np.max(local_add[:,0]) - np.min(local_add[:,0])) + plus ) * (np.abs(np.max(local_add[:,1]) - np.min(local_add[:,1]))+ plus) * (np.abs(np.max(local_add[:,2]) - np.min(local_add[:,2]))+ plus )  
        nmbr   = len(local_add)
        cell_size = (vol/nmbr)**(1/3)
        
        # spatial hash map representation
        # spH_localMapWCRep = SpatialHash(local_add, cell_size)
        spH_gridWC, spH_localMapWCRep = build_spatial_hash(local_add, cell_size, Dict.empty( key_type=types.UniTuple(types.int64, 3), value_type=types.ListType(types.float64[:])) )
        
        
        newPtsCamCoord = world2CurrentCam(local_add, systTransform)
        
        vol = (np.abs(np.max(newPtsCamCoord[:,0]) - np.min(newPtsCamCoord[:,0])) + plus ) * (np.abs(np.max(newPtsCamCoord[:,1]) - np.min(newPtsCamCoord[:,1]))+ plus) * (np.abs(np.max(newPtsCamCoord[:,2]) - np.min(newPtsCamCoord[:,2]))+ plus )
        nmbr   = len(newPtsCamCoord)
        cell_size = (vol/nmbr)**(1/3)
        
        # spH_localMapCamCoords = SpatialHash(newPtsCamCoord, cell_size)
        spH_localMapCC_grid, spH_localMapCamCoords = build_spatial_hash(newPtsCamCoord, cell_size, Dict.empty( key_type=types.UniTuple(types.int64, 3), value_type=types.ListType(types.float64[:])) )
        
    else:
        print("Error: Zero Points to add. ----> Hard Fault")
        exit(0)
    
    return spH_localMapWCRep , spH_gridWC, spH_localMapCamCoords, spH_localMapCC_grid



def filterByProbability(pts, p):
    """
    esta función deja el p% de los puntos (pts) y elimina el resto
    """
    n = len(pts)
    #calculo cuántos tengo que eliminar como: (total de puntos - cant. a conservar)  
    num_to_remove = int(n - (n * p))
    
    if num_to_remove !=0:
        # Eliminar muestras aleatoriamente
        indices_to_remove = np.random.choice(n, size=num_to_remove, replace=False)
        
        # Crear una máscara para conservar los puntos que no están en los índices aleatorios
        mask = np.ones(n, dtype=bool)  # Inicialmente, todos los puntos se mantienen
        mask[indices_to_remove] = False  # Marcar como False los índices a eliminar
        
        # Filtrar los puntos usando la máscara
        filt_points = pts[mask]
    else:
        filt_points = pts
    
    return filt_points

# @njit
def mapPrunning(mapBuff, newPts,max_storage_level, pts_prob):
    #primero agrego los puntos
    totalMap = np.vstack((mapBuff, newPts))
    
    n=len(totalMap) # Número total de puntos
    
    #calculo cuánto me pasé de la cota
    num_to_remove = len(totalMap) - max_storage_level
    
    # Eliminar muestras aleatoriamente
    try:
        indices_to_remove = np.random.choice(n, size=num_to_remove, replace=False)
    except ValueError:
        a=1
    # Crear una máscara para conservar los puntos que no están en los índices aleatorios
    mask = np.ones(n, dtype=bool)  # Inicialmente, todos los puntos se mantienen
    mask[indices_to_remove] = False  # Marcar como False los índices a eliminar
    
    # Filtrar los puntos usando la máscara
    prunnedMap = totalMap[mask]
    
    new_pts_prob = pts_prob * ( max_storage_level / len(totalMap) )
    
    return prunnedMap, new_pts_prob



































