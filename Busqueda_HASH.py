#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb 20 09:39:10 2025

@author: jeremias
"""

import numpy as np
import cProfile
import pstats
from numba import njit
import open3d as o3d
import numba as nb


class SpatialHash:
    def __init__(self, points, cell_size):
        self.cell_size = cell_size
        self.grid = {}
        self.points = points

        for p in points:
            cell = self._hash_point(p)
            if cell not in self.grid:
                self.grid[cell] = []
            self.grid[cell].append(p)

    def _hash_point(self, p):
        """Convierte una coordenada en un índice de celda"""
        return tuple((p // self.cell_size).astype(int))

    
    def nearest(self, pp):
        """Busca el punto más cercano a 'pp' en la misma celda y vecinas"""
        cell = self._hash_point(pp)
        candidates = []

        # Buscar en la celda y en celdas vecinas
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    neighbor_cell = (cell[0] + dx, cell[1] + dy, cell[2] + dz)
                    if neighbor_cell in self.grid:
                        candidates.extend(self.grid[neighbor_cell])

        if not candidates:
            return None  # Si no hay candidatos, devuelve None
        
        # Seleccionar el punto más cercano
        pp = np.array(pp)
        # return min(candidates, key=lambda p: np.linalg.norm(p - pp)) 
        return min(candidates, key=lambda p: ((p[0] - pp[0])**2 + (p[1] - pp[1])**2 + (p[2] - pp[2])**2)**(0.5)) 




@nb.njit
def _hash_point(p, cell_size):
    """Convierte una coordenada en un índice de celda."""
    return (int(p[0] // cell_size), int(p[1] // cell_size), int(p[2] // cell_size))

@nb.njit
def compute_distance(p1, p2):
    """Calcula la distancia euclidiana entre dos puntos."""
    return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2 + (p1[2] - p2[2])**2)**(0.5)

@nb.njit
def find_nearest(pp, candidates):
    """Encuentra el punto más cercano entre los candidatos."""
    if len(candidates) == 0:
        return np.array([0.0, 0.0, 0.0])  # Inicializa con un array en lugar de un escalar

    min_dist = np.inf
    nearest_pt = candidates[0]  # Inicializa con el primer candidato
    for p in candidates:
        dist = compute_distance(p, pp)
        if dist < min_dist:
            min_dist = dist
            nearest_pt = p
    return nearest_pt

class SpatialHash2:
    def __init__(self, points, cell_size):
        self.cell_size = cell_size
        self.grid = {}
        self.points = np.asarray(points, dtype=np.float64)

        for p in self.points:
            cell = _hash_point(p, self.cell_size)
            if cell not in self.grid:
                self.grid[cell] = []
            self.grid[cell].append(p)

    def nearest(self, pp):
        """Busca el punto más cercano a 'pp' en la misma celda y vecinas."""
        cell = _hash_point(pp, self.cell_size)
        candidates = []

        # Buscar en la celda y en celdas vecinas
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    neighbor_cell = (cell[0] + dx, cell[1] + dy, cell[2] + dz)
                    if neighbor_cell in self.grid:
                        candidates.extend(self.grid[neighbor_cell])

        return find_nearest(pp, np.array(candidates, dtype=np.float64))
    

def mapPotential(queryCloud, spatial_hash_map):
    """
    itera sobre todos los puntos de la nube de consulta y 
    encuentra aquel landmark que está más cerca en términos de la distancia euclídea.
    Luego acumula las distancias 
    """
    acc_error = 0 
    
    for pt in queryCloud:
        nearest_pt = spatial_hash_map.nearest(pt)
        
        if np.all(nearest_pt==None):
            acc_error += 1
        else:
            acc_error += ((nearest_pt[0] - pt[0])**2 + (nearest_pt[1] - pt[1])**2 + (nearest_pt[2] - pt[2])**2)**(0.5)
    
    return acc_error/len(queryCloud)

def mapPotential2(queryCloud, spatial_hash_map):
    """
    itera sobre todos los puntos de la nube de consulta y 
    encuentra aquel landmark que está más cerca en términos de la distancia euclídea.
    Luego acumula las distancias 
    """
    acc_error = 0 
    
    for pt in queryCloud:
        nearest_pt = spatial_hash_map.nearest(pt)
        
        if np.all(nearest_pt==0):
            acc_error += 1
        else:
            acc_error += ((nearest_pt[0] - pt[0])**2 + (nearest_pt[1] - pt[1])**2 + (nearest_pt[2] - pt[2])**2)**(0.5)
    
    return acc_error/len(queryCloud)


with cProfile.Profile() as profile:   
    nube = np.load('nube1.npy')
    query_Cloud = np.load('nube2.npy')
    
    vol = (np.max(nube[:,0]) - np.min(nube[:,0])) * (np.max(nube[:,1]) - np.min(nube[:,1])) * (np.max(nube[:,2]) - np.min(nube[:,2]))
    nmbr   = len(nube)
    
    cell_size_auto = (vol/nmbr)**(1/3)
    
    cell_size = 1 # Tamaño de celda
    spatial_hash1 = SpatialHash(nube, cell_size_auto)
    spatial_hash2 = SpatialHash2(nube, cell_size_auto)
    	
    print("acc_error1", mapPotential(query_Cloud, spatial_hash1))
    print("acc_error2", mapPotential2(query_Cloud, spatial_hash2))
        
    
    # results = pstats.Stats(profile)
    # results.sort_stats(pstats.SortKey.TIME)
    # results.print_stats(10)
    # results.dump_stats("pruebaConHash.prof") 










