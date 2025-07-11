#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
import alphashape
from shapely.geometry.polygon import orient
from numba import njit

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
    # if shape.geom_type == 'MultiPolygon': #two polygons detected, normally type is 'Polygon'
    #     areaTotal = 0
    #     areaMax = 0
    #     for polyIndex, polygon in enumerate(shape.geoms):
    #         if polygon.area > areaMax:
    #             areaMax = polygon.area
    #         areaTotal += polygon.area
    #     shapePercentage = areaMax/areaTotal
    # else: #single shape so all area is 100% in it.
    #     shapePercentage = 1.0
    # return shapePercentage
    if shape.geom_type == 'MultiPolygon': #multiple polygons detected, normally type is 'Polygon'
        areaTotal = 0
        indexMax = 0
        areaMax = 0
        for polyIndex, polygon in enumerate(shape.geoms):
            currentArea = polygon.area
            if currentArea > areaMax:
                indexMax = polyIndex
                areaMax = currentArea
            areaTotal += currentArea
        shapePercentage = areaMax/areaTotal
        return shapePercentage, indexMax
        # largest = max(shape.geoms, key=lambda p: p.area)
    else:
        return 1.0, None

def getOrderParameters(poss, orients, shapes):
    iterations = len(poss)
    polarizations = np.zeros(iterations)
    millings = np.zeros(iterations)
    shapePercentages = np.zeros(iterations)
    for i in range(iterations):
        polarizations[i] = polarizationOrderParameter(poss[i], orients[i])
        centeredPos = poss[i] - list(shapes[i].centroid.coords[0]) #should work even if shape is a MultiPolygon
        millings[i] = millingOrderParameter(centeredPos, orients[i])
        shapePercentages[i], _ = shapePercentageOrderParameter(shapes[i])
    return polarizations, millings, shapePercentages

def makerOrderParameterPlot(order1, order2, order3, labels = ["Polarization", "Milling", "Relative area of biggest shape"]):
    fig, ax = plt.subplots(constrained_layout=True, figsize = (16.0, 9)) # double the conventional size
    fig.suptitle("Order parameters")
    ax.plot(order1, label = labels[0])
    ax.plot(order2, label = labels[1])
    ax.plot(order3, label = labels[2])
    ax.set_xlim(0, len(order1))
    ax.legend()
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Order parameter")
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)

    # Enable minor ticks for finer grid
    ax.minorticks_on()
    ax.tick_params(which='major', length=6)
    ax.tick_params(which='minor', length=3, color='gray')
    return fig

# @njit
# def numbaGetContour(nicePoints, Lx, cutoff = 10):
#     mask = nicePoints[:,1] > cutoff
#     masked = nicePoints[mask]
#     tot = len(masked)

#     rightPoint = np.array([2 * Lx, 0], dtype=np.float32)
#     firstIndex = -1
#     for i in range(tot):
#         point = masked[i]
#         if point[0] > Lx and point[0] < rightPoint[0]: # find index of rightmost point
#             rightPoint = point
#             firstIndex = i
#     pair = rightPoint - np.array([Lx,0]).astype(np.float32)

#     if masked[firstIndex - 1][0] < Lx:
#         direction = -1 #direction to take to find pair
#     else:
#         direction = +1

#     counter = 1
#     minDist = 100.0
#     lastIndex = -1
#     while True:
#         index = (firstIndex + counter * direction) % tot
#         pointer = masked[index] - pair
#         dist = pointer[0]**2 + pointer[1]**2
#         if dist < minDist:
#             minDist = dist
#         if dist < 1e-4:
#             lastIndex = index
#             break
#         counter +=1
#         if counter > tot:
#             # print(f'Couldnt find min dist is {minDist:.2e}')
#             print('Couldnt find min dist is ')
#             return masked

#     if direction == -1:
#         if lastIndex > firstIndex:
#             newPoints = np.concatenate((masked[lastIndex:tot], masked[0:firstIndex]))
#         else:
#             newPoints = masked[lastIndex:firstIndex]
#     else:
#         if lastIndex > firstIndex:
#             newPoints = masked[firstIndex:lastIndex]
#         else: # it went through zero
#             newPoints = np.concatenate((masked[firstIndex:tot], masked[0:lastIndex]))
#     return newPoints

# def getUpperBoundary(pos, Lx, margin = 8):
#     extras = pos[:,0] < margin
#     posLeft = pos[extras] + np.array([Lx,0]).astype(np.float32)
#     posFinal = np.concatenate((pos, posLeft))
#     totalShape = alphashape.alphashape(posFinal, alpha=0.3)

#     shapePercentage, indexMax = shapePercentageOrderParameter(totalShape)
#     if indexMax is None: #single polygon detected
#         shape = totalShape
#     else: #multiple polygons detected, normally type is 'Polygon'
#         shape = totalShape.geoms[indexMax]
#     shape_x, shape_y = shape.exterior.coords.xy
#     cutoff = list(shape.centroid.coords[0])[1] # get y coordinate of centroid
    
#     nicePoints = np.column_stack((shape_x[1:], shape_y[1:])) #the first and last point are the same so we eliminate the first
#     newPoints = numbaGetContour(nicePoints.astype(np.float32), Lx, cutoff)
#     return newPoints, shapePercentage

def getUpperBoundary(pos, Lx, margin = 7, alpha = 0.3):
    extras = pos[:,0] < margin
    posLeft = pos[extras] + np.array([Lx,0]).astype(np.float32)
    posFinal = np.concatenate((pos, posLeft))
    totalShape = alphashape.alphashape(posFinal, alpha)

    shapePercentage, indexMax = shapePercentageOrderParameter(totalShape)
    if indexMax is None: #single polygon detected
        shape = totalShape
    else: #multiple polygons detected, normally type is 'Polygon'
        shape = totalShape.geoms[indexMax]
    shapeCounterClockwise = orient(shape, sign = +1.0)  # Ensures counter-clockwise orientation
    shape_x, shape_y = shapeCounterClockwise.exterior.coords.xy
    centroid = list(shapeCounterClockwise.centroid.coords[0])[1] # get y coordinate of centroid
    
    nicePoints = np.column_stack((shape_x[1:], shape_y[1:])) #the first and last point are the same so we eliminate the first
    newPoints = numbaGetContour2(nicePoints.astype(np.float32), Lx, cutoff = 2*centroid/3)
    return newPoints, shapePercentage

@njit
def numbaGetContour2(nicePoints, Lx, cutoff = 10):
    mask = nicePoints[:,1] > cutoff
    masked = nicePoints[mask]
    tot = len(masked)

    rightPoint = np.array([2 * Lx, 0], dtype=np.float32)
    firstIndex = -1
    for i in range(tot):
        point = masked[i]
        pointNext = masked[(i + 1) % tot]
        if point[0] > Lx and pointNext[0] < Lx: # find index of point just outside boundary
            rightPoint = point
            firstIndex = i
            break
    pair = rightPoint - np.array([Lx,0]).astype(np.float32)

    counter = 1
    while True:
        index = (firstIndex + counter) % tot
        pointer = masked[index] - pair
        dist = pointer[0]**2 + pointer[1]**2
        if dist < 1e-4:
            lastIndex = index
            break
        counter +=1
        if counter > tot:
            # print(f'Couldnt find min dist is {minDist:.2e}')
            print('Couldnt find upper boundary, returning full contour.')
            return masked

    if lastIndex > firstIndex:
        newPoints = masked[firstIndex:lastIndex + 1] # to ensure lastIndex is included
    else: # it went through zero
        newPoints = np.concatenate((masked[firstIndex:tot], masked[0:lastIndex + 1]))
    return newPoints