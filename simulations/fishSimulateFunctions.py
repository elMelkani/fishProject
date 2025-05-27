#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt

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

def shapePercentageOrderParameter(shape):
    if shape.geom_type == 'MultiPolygon': #two polygons detected, normally type is 'Polygon'
        areaTotal = 0
        areaMax = 0
        for polyIndex, polygon in enumerate(shape.geoms):
            if polygon.area > areaMax:
                areaMax = polygon.area
            areaTotal += polygon.area
        shapePercentage = areaMax/areaTotal
    else: #single shape so all area is 100% in it.
        shapePercentage = 1.0
    return shapePercentage

def getOrderParameters(poss, orients, shapes):
    iterations = len(poss)
    polarizations = np.zeros(iterations)
    millings = np.zeros(iterations)
    shapePercentages = np.zeros(iterations)
    for i in range(iterations):
        polarizations[i] = polarizationOrderParameter(poss[i], orients[i])
        centeredPos = poss[i] - list(shapes[i].centroid.coords[0]) #should work even if shape is a MultiPolygon
        millings[i] = millingOrderParameter(centeredPos, orients[i])
        shapePercentages[i] = shapePercentageOrderParameter(shapes[i])
    return polarizations, millings, shapePercentages

def makerOrderParameterPlot(polarizations, millings, shapePercentages):
    fig, ax = plt.subplots(constrained_layout=True, figsize = (16.0, 9)) # double the conventional size
    fig.suptitle("Polarization and milling order parameters")
    ax.plot(polarizations, label = "Polarization")
    ax.plot(millings, label = "Milling")
    ax.plot(shapePercentages, label = "Relative area of biggest shape")
    ax.set_xlim(0, len(polarizations))
    ax.legend()
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Order parameter")
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)

    # Enable minor ticks for finer grid
    ax.minorticks_on()
    ax.tick_params(which='major', length=6)
    ax.tick_params(which='minor', length=3, color='gray')
    return fig