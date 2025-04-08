#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np

def normalizeAngle(angs):
    angs = angs % (2*np.pi) #angles in [0, 2np.pi)
    inside = angs <= np.pi
    return inside*angs + ~inside*(angs - 2*np.pi) #in -pi to pi

def pointer(pos1, pos2): 
    #gives arrow pointing from fish at pos1 to fish at pos2; haven't accounted for boundaries yet because of c.o.m. enforcement
    return pos2[:,0] - pos1[:,0] + 1j*pos2[:,1] - 1j*pos1[:,1]

def polarizationOrderParameter(pos, orient):
    return np.abs(np.mean(np.exp(1j*orient)))

def millingOrderParameter(centeredPos, orient): #centeredPos is the position of the fish relative to the center of mass
    rHats = centeredPos/np.linalg.norm(centeredPos, axis=1)[:, None] #unit vectors pointing from center to fish
    # Adding [:, None] reshapes it from (N,) to (N,1), allowing proper element-wise division across both columns.
    crossProducts = rHats[:,0]*np.sin(orient) - rHats[:,1]*np.cos(orient)
    return np.abs(np.mean(crossProducts))