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
import matplotlib.colors as mcolors

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from simulationRectilinearClass import fishSimulationRect
from fishSimulateFunctions import normalizeAngle, polarizationOrderParameter

plt.ioff() #turn off interactive mode

cmap=sns.color_palette("icefire", as_cmap=True)
def circular_colormap(value):
    # Normalize the value to the range [0, 1] with periodicity
    normalized_value = (value + 2 * np.pi) % (2 * np.pi) / (2 * np.pi)
    return cmap(normalized_value)

def randomPositions():
    posAngs = np.random.uniform(-np.pi, np.pi, size = N).astype(np.float16) #precision up to 10^(-5)
    r1 = params['ro']
    r2 = np.sqrt(r1**2+N/2)
    posRads = np.random.uniform(r1, 1.2*r2, size = N).astype(np.float16)
    iPos = np.full((N, 2), 0.5*Ly)
    iPos[:,0] += posRads*np.cos(posAngs)
    iPos[:,1] += posRads*np.sin(posAngs)
    return iPos

np.random.seed(123)

packing = 0.8

# N, iterations = 2000, 20000 #use N 4500
# Lx = 50*2
# Ly = 8*N*packing/Lx

# some good params: packing = 0.8, N = 2000, Lx = 35*2, Ly = 8*N*packing/Lx, ro = 9, ra = 9.7, sigma = 0.1, alpha = np.pi*270/180, omega = np.pi*20/180
# also works for N = 5000, Lx = 100*2

N, iterations = 8000, 20000 #use N 4500
Lx = 160*2
Ly = np.pi*N*packing/Lx
boundaryDynamics = True 

params = {
    "rr": 1.0, #radius of repulsion zone
    "ro": 9.0, #radius of orientation zone
    "ra": 9.7, # 7 radius of attraction zone
    "dt": 1.0,
    "v0": 0.1, # 25 should always be smaller than rr/dt
    "sigma": 0.1, #strength of noise
    "alpha": np.pi*270/180, #field of perception
    "omega": np.pi*20/180, #max turning speed in radians per unit time
    "Lx": Lx, #
    "Ly": Ly,
    "N": N,
    "iterations": iterations,
    "alphaParameter": 0.75,
    "boundaryDynamics": boundaryDynamics,
    "seed": 21
}
fishObject = 'quiver'
print(f'{Lx}, {Ly}')

pos = (np.random.rand(N, 2)).astype(np.float32)
orient = np.zeros(N).astype(np.float32)

fig, ax= plt.subplots(layout="constrained", figsize = (7, 7*Ly/Lx))
ax.set_xlim([0, Lx])
ax.set_ylim([0, Ly])
if boundaryDynamics:
    ax.axhline(y = 2*params['ra'], color='k', linestyle='--')
plt.tick_params(left = False, right = False , labelleft = False , labelbottom = False, bottom = False)
plt.gca().set_aspect('equal')


if fishObject == "quiver":
    qv = ax.quiver(pos[:,0], pos[:,1], np.cos(orient[:]), np.sin(orient[:]), normalizeAngle(orient[:]), clim=[-np.pi, np.pi], cmap=sns.color_palette("icefire", as_cmap=True))
elif fishObject == "rings":
    rr = params['rr']
    circAll=[]
    for j in range(N):
        circ = plt.Circle((pos[j,0],pos[j,1]), rr/2, edgecolor=circular_colormap(normalizeAngle(orient[j])), linewidth=2, linestyle = 'solid', alpha=1, fill=False)
        circAll.append(ax.add_artist(circ))

time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes)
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

    try:
        pos, orient, shape = next(gen)
    except StopIteration as e: #The generator is exhausted
        successBool = e.value  # Capture the returned value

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
        # contourPoints, shapePercentage = getUpperBoundary(pos, Lx)
        # plotShape.set_data(contourPoints[:,0], contourPoints[:,1])
        # plotShape.set_data(shape[:,0], shape[:,1])
        # animationTuple += (plotShape,)
        pass

    # pol = polarizationOrderParameter(pos, orient)
    meanPol = np.mean(np.exp(1j*orient))
    # time_text.set_text(f"Iter: {i}, Pol: {pol:.2f}, Shape %: {shapePercentage:.2f}")
    time_text.set_text(f"Iter: {i}, $P_x$: {meanPol.real:.2f}, $P_y$: {meanPol.imag:.2f}")
    animationTuple += (time_text,)

    return animationTuple

anim = FuncAnimation(fig, animate, np.arange(1, 300000), interval = 1, blit = True)

plt.show()
