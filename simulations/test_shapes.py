#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import alphashape
import matplotlib.pyplot as plt

def scatterPoints(N, center, innerRadius, oouterRadius):
    posAngs = np.random.uniform(-np.pi, np.pi, size = N).astype(np.float16) #precision up to 10^(-5)
    posRads = np.random.uniform(innerRadius, oouterRadius, size = N).astype(np.float16)
    iPos = np.full((N, 2), center)
    iPos[:,0] += posRads*np.cos(posAngs)
    iPos[:,1] += posRads*np.sin(posAngs)
    return iPos


def analyzeShape(shape):
    print(f"Shape has bounds {shape.bounds}")
    print(f"Shape has centroid {shape.centroid}")
    print(f"Shape of type {shape.geom_type}")
    if shape.geom_type == "Polygon":
        print(f"Shape described by points {shape.exterior.coords.xy}")

def plotShape(ax, shape, style = "k-"):
    if shape.geom_type == "Polygon":
        shape_x, shape_y = shape.exterior.coords.xy
        ax.plot(shape_x, shape_y, style, lw=2)
    if shape.geom_type == "MultiPolygon":
        largest = max(shape.geoms, key=lambda p: p.area)
        for i, polygon in enumerate(shape.geoms):
            if polygon == largest:
                plotShape(ax, polygon, "k-")
            else:
                plotShape(ax, polygon, "r-")

np.random.seed(1)
alpha = 0.9
fig, ax = plt.subplots(constrained_layout=True, figsize=(18,12))
circle = plt.Circle((10, 10), 1/alpha, fill=False, color='blue', linewidth=2)
ax.add_patch(circle)

#Normal shape

pos1 = scatterPoints(300, 40., 2, 10)
shape = alphashape.alphashape(pos1, alpha = alpha)

analyzeShape(shape)
plotShape(ax, shape)
ax.scatter(pos1[:,0], pos1[:,1])

#Shape with interior holes

pos2 = scatterPoints(800, 10., 10, 30)
shape = alphashape.alphashape(pos2, alpha = alpha)

analyzeShape(shape)
plotShape(ax, shape)
ax.scatter(pos2[:,0], pos2[:,1])
