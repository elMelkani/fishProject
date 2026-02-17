#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 22 09:29:46 2024 by amelkani
"""
#https://francescoturci.net/2020/06/19/minimal-vicsek-model-in-python/
#use heaviside for turning
#use complex64 or lower to speed up while making noise
#use initialize of animation

import seaborn as sns
import numpy as np

# import matplotlib
# matplotlib.use("TkAgg")
# print(matplotlib.get_backend())

import matplotlib.colors as mcolors

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

import sys
sys.path.append('/Volumes/Home Bartololab3/fishProject')

from simulationRectilinearClass import fishSimulationRect
from fishSimulateFunctions import normalizeAngle, polarizationOrderParameter, shapePercentageOrderParameter

plt.ioff() #turn off interactive mode
np.random.seed(123)
cmap=sns.color_palette("icefire", as_cmap=True)

def circular_colormap(value):
    # Normalize the value to the range [0, 1] with periodicity
    normalized_value = (value + 2 * np.pi) % (2 * np.pi) / (2 * np.pi)
    return cmap(normalized_value)

def randomPositions():
    posAngs = np.random.uniform(-np.pi, np.pi, size = N).astype(np.float16) #precision up to 10^(-5)
    r1 = params['ro']
    r2 = np.sqrt(r1**2+N/2)
    posRads = np.random.uniform(r1, 1.6*r2, size = N).astype(np.float16)
    iPos = np.full((N, 2), 0.5*Ly)
    iPos[:,0] += posRads*np.cos(posAngs)
    iPos[:,1] += posRads*np.sin(posAngs)
    return iPos

N, iterations = 3000, 15000 #use N 4500
boundaryDynamics = True 
if boundaryDynamics:
    Lx = 150
    packing = 1.5 # 0.8
    Ly = np.pi*N*packing/Lx
else:
    Lx = 190
    Ly = 190

params = {
    "rr": 1.0, #radius of repulsion zone
    "ro": 9.0, #radius of orientation zone
    "ra": 9.001, # 7 radius of attraction zone
    "dt": 1.0,
    "v0": 0.4, # 25 should always be smaller than rr/dt
    "sigma": 0.3, #strength of noise
    "alpha": np.pi*230/180, #field of perception
    "omega": np.pi*6/180, #max turning speed in radians per unit time
    "Lx": Lx, #
    "Ly": Ly,
    "N": N,
    "iterations": iterations,
    "alphaParameter": 0.3,
    "boundaryDynamics": boundaryDynamics,
    "guidePortionFromLast": 9.7, #guide fish if they are less than this value above the most bottom fish
    "seed": 21,
    "noShapes": True
}

# params = {
#     "rr": 1.0, #radius of repulsion zone
#     "ro": 7.0, #radius of orientation zone
#     "ra": 7.002, # 7 radius of attraction zone
#     "dt": 1.0,
#     "v0": 0.3, # 25 should always be smaller than rr/dt
#     "sigma": 0.1, #strength of noise
#     "alpha": np.pi*300/180, #field of perception
#     "omega": np.pi*6/180, #max turning speed in radians per unit time
#     "Lx": Lx, #
#     "Ly": Ly,
#     "N": N,
#     "iterations": iterations,
#     "alphaParameter": 0.3,
#     "boundaryDynamics": boundaryDynamics,
#     "guidePortionFromLast": 9.7, #guide fish if they are less than this value above the most bottom fish
#     "seed": 21,
#     "noShapes": True
# }

# params = {
#     "rr": 1.0, #radius of repulsion zone
#     "ro": 7.0, #radius of orientation zone
#     "ra": 7.001, # 7 radius of attraction zone
#     "dt": 1.0,
#     "v0": 0.2, # 25 should always be smaller than rr/dt
#     "sigma": 0.01, #strength of noise
#     "alpha": np.pi*300/180, #field of perception
#     "omega": np.pi*6/180, #max turning speed in radians per unit time
#     "Lx": Lx, #
#     "Ly": Ly,
#     "N": N,
#     "iterations": iterations,
#     "alphaParameter": 0.3,
#     "boundaryDynamics": boundaryDynamics,
#     "guidePortionFromLast": 9.7, #guide fish if they are less than this value above the most bottom fish
#     "seed": 21,
#     "noShapes": True
# }

# params = {
#     "rr": 1.0, #radius of repulsion zone
#     "ro": 7.0, #radius of orientation zone
#     "ra": 7.001, # 7 radius of attraction zone
#     "dt": 1.0,
#     "v0": 0.1, # 25 should always be smaller than rr/dt
#     "sigma": 0.1, #strength of noise
#     "alpha": np.pi*300/180, #field of perception
#     "omega": np.pi*8/180, #max turning speed in radians per unit time
#     "Lx": Lx, #
#     "Ly": Ly,
#     "N": N,
#     "iterations": iterations,
#     "alphaParameter": 0.3,
#     "boundaryDynamics": boundaryDynamics,
#     "guidePortionFromLast": 9.7, #guide fish if they are less than this value above the most bottom fish
#     "seed": 21,
#     "noShapes": True
# }
fishObject = 'quiver'
print(f'{Lx}, {Ly}')

pos = (np.random.rand(N, 2)).astype(np.float32)
orient = np.zeros(N).astype(np.float32)

fig, ax= plt.subplots(layout="constrained", figsize = (7, 7*Ly/Lx))
ax.set_xlim([0, Lx])
ax.set_ylim([0, Ly])
plt.tick_params(left = False, right = False , labelleft = False , labelbottom = False, bottom = False)
plt.gca().set_aspect('equal')

if boundaryDynamics:
    boundaryLine = ax.axhline(y = 2*params['ra'], color='k', linestyle='--') #FIXME
if fishObject == "quiver":
    qv = ax.quiver(pos[:,0], pos[:,1], np.cos(orient[:]), np.sin(orient[:]), normalizeAngle(orient[:]), clim=[-np.pi, np.pi], cmap=sns.color_palette("icefire", as_cmap=True))
elif fishObject == "rings":
    rr = params['rr']
    circAll=[]
    for j in range(N):
        circ = plt.Circle((pos[j,0],pos[j,1]), rr/2, edgecolor=circular_colormap(normalizeAngle(orient[j])), linewidth=2, linestyle = 'solid', alpha=1, fill=False)
        circAll.append(ax.add_artist(circ))

time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes)
if not params['noShapes']:
    plotShape, = ax.plot([], [], 'r-', lw=2)

N2 = 1
circRep = []
circAtt = []
circOri = []
for i in range(N2):
    circ = plt.Circle((pos[i,0],pos[i,1]), params['rr'], facecolor=mcolors.to_rgba('red', alpha=0.2), edgecolor=mcolors.to_rgba('red', alpha=1.0), linestyle = 'dotted', linewidth=1.5, fill=True)
    circRep.append(ax.add_artist(circ))
    circ = plt.Circle((pos[i,0],pos[i,1]), params['ra'], facecolor=mcolors.to_rgba('green', alpha=0.2), edgecolor=mcolors.to_rgba('green', alpha=1.0), linestyle = 'dotted', linewidth=1.5, fill=True)
    circAtt.append(ax.add_patch(circ))
    circ = plt.Circle((pos[i,0],pos[i,1]), params['ro'], facecolor=mcolors.to_rgba('blue', alpha=0.2), edgecolor=mcolors.to_rgba('blue', alpha=1.0), linestyle = 'dotted', linewidth=1.5, fill=True)
    circOri.append(ax.add_artist(circ))

if boundaryDynamics:
    simulator = fishSimulationRect(params)
else:
    iPos = randomPositions().astype(np.float32) #initial positions
    iOrient = np.angle((iPos[:,1] - Lx/2) -1j*(iPos[:,0] - Lx/2)).astype(np.float32)
    simulator = fishSimulationRect(params, iPos, iOrient)
gen = simulator.simulateContinuous() #create a generator

def animate(i):
    animationTuple = ()

    if params['boundaryDynamics']:
        try:
            pos, orient, shape, guideValue = next(gen)
        except StopIteration as e: #The generator is exhausted
            successBool = e.value  # Capture the returned value
    else:
        try:
            pos, orient, shape = next(gen)
        except StopIteration as e: #The generator is exhausted
            successBool = e.value  # Capture the returned value

    # print(pos)

    if fishObject == "quiver":
        qv.set_offsets(pos)
        qv.set_UVC(np.cos(orient), np.sin(orient), normalizeAngle(orient))
        animationTuple = animationTuple + (qv,)
    elif fishObject == "rings":
        for j in range(N):
            circAll[j].set_edgecolor(circular_colormap(normalizeAngle(orient[j])))
            circAll[j].center = pos[j,0], pos[j,1]
        animationTuple = animationTuple + tuple(circAll)

    for j in range(N2):
        circRep[j].center = pos[j,0], pos[j,1]
        circOri[j].center = pos[j,0], pos[j,1]
        circAtt[j].center = pos[j,0], pos[j,1]
    animationTuple += tuple(circOri + circAtt + circRep)

    if params['boundaryDynamics']:
        boundaryLine.set_ydata([guideValue, guideValue])
        animationTuple += (boundaryLine,)

        if not params['noShapes']:

            plotShape.set_data(shape[:,0], shape[:,1])
            animationTuple = animationTuple + (plotShape,)
    
    elif not params['noShapes']:
        _, indexMax = shapePercentageOrderParameter(shape)
        if indexMax is not None: # multiple shapes
            shape = shape.geoms[indexMax]
        shape_x, shape_y = shape.exterior.coords.xy # i return a polygon type for this case
        plotShape.set_data(shape_x, shape_y)
        animationTuple = animationTuple + (plotShape,)

    # pol = polarizationOrderParameter(pos, orient)
    meanPol = np.mean(np.exp(1j*orient))
    # time_text.set_text(f"Iter: {i}, Pol: {pol:.2f}, Shape %: {shapePercentage:.2f}")
    time_text.set_text(f"Iter: {i}, $P_x$: {meanPol.real:.2f}, $P_y$: {meanPol.imag:.2f}")
    animationTuple += (time_text,)

    return animationTuple

anim = FuncAnimation(fig, animate, np.arange(1, 300000), interval = 1, blit = True)
plt.show()
