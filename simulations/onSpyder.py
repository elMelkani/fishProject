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

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import alphashape

from simulationRectilinearClass import fishSimulation
from fishSimulateFunctions import normalizeAngle

plt.ioff() #turn off interactive mode

cmap=sns.color_palette("icefire", as_cmap=True)
def circular_colormap(value):
    # Normalize the value to the range [0, 1] with periodicity
    normalized_value = (value + 2 * np.pi) % (2 * np.pi) / (2 * np.pi)
    return cmap(normalized_value)

def getShape(pos):
    margin = 0.1*Lx
    extras = Lx - margin < pos[:,0]
    posRight = pos[extras] - np.array([Lx,0]).astype(np.float32)
    posFinal = np.concatenate((pos, posRight))
    return alphashape.alphashape(posFinal, alpha=0.3)


np.random.seed(123)

N, iterations = 4500, 20

params = {
    "rr": 1.0, #radius of repulsion zone
    "ro": 6.0, #radius of orientation zone
    "ra": 7.0, #radius of attraction zone
    "dt": 1.0,
    "v0": 0.15, #should always be smaller than rr/dt
    "sigma": 0.15, #strength of noise
    "alpha": np.pi*250/180, #field of perception
    "omega": np.pi*20/180, #max turning speed in radians per unit time
    "Lx": 100*2, #
    "Ly": 40*2,
    "N": N,
    "iterations": iterations,
    "alphaParameter": 0.3,
    "seed": 21
}
fishObject = 'quiver'

Lx = params['Lx']
Ly = params['Ly']
print(f'{Lx}, {Ly}')

pos = (np.random.rand(N, 2)).astype(np.float32)
pos[:,0] = pos[:,0]*Lx # length in x direction
pos[:,1] = pos[:,1]*Ly # length in y direction
# orient = np.random.uniform(-np.pi, np.pi, size=N).astype(np.float32)
orient = np.zeros(N).astype(np.float32)

fig, ax= plt.subplots(layout="constrained", figsize = (10, 10*Ly/Lx))
ax.set_xlim([0, Lx])
ax.set_ylim([0, Ly])


if fishObject == "quiver":
    qv = ax.quiver(pos[:,0], pos[:,1], np.cos(orient[:]), np.sin(orient[:]), normalizeAngle(orient[:]), clim=[-np.pi, np.pi], cmap=sns.color_palette("icefire", as_cmap=True))
elif fishObject == "rings":
    rr = params['rr']
    circAll=[]
    for j in range(N):
        circ = plt.Circle((pos[j,0],pos[j,1]), rr/2, edgecolor=circular_colormap(normalizeAngle(orient[j])), linewidth=2, linestyle = 'solid', alpha=1, fill=False)
        circAll.append(ax.add_artist(circ))

time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes)

# shape = alphashape.alphashape(pos, alpha = 0.3/rr)
# shape_x, shape_y = shape.exterior.coords.xy
# plotShape, = ax.plot(shape_x, shape_y, 'r-', lw=2)


N2 = 1
circAtt = []
circOri = []
for i in range(N2):
    circ = plt.Circle((pos[i,0],pos[i,1]), params['ra'], color='green', linestyle = 'dotted', fill=False)
    circAtt.append(ax.add_patch(circ))
    circ = plt.Circle((pos[i,0],pos[i,1]), params['ro'], color='blue', linestyle = 'dotted', fill=False)
    circOri.append(ax.add_artist(circ))

simulator = fishSimulation(params)
gen = simulator.simulateContinuous() #create a generator

"""
poss = []
orients = []
while True:
    try:
        pos, orient, shape = next(gen)
        poss.append(pos)
        orients.append(orient)
    except StopIteration as e: #The generator is exhausted
        break  # Exit loop when generator is exhausted
                # if the run was successful, endIter is iteration.
"""

#Hint: Column elements are the neighbours of the row element which is the fish in consideration
###Pointers needs to account for boundary conditions
def animate(i):
    animationTuple = ()

    try:
        pos, orient, shape = next(gen)
    except StopIteration as e: #The generator is exhausted
        successBool = e.value  # Capture the returned value
    # pos = poss[i]
    # orient = orients[i]
    if fishObject == "quiver":
        qv.set_offsets(pos)
        qv.set_UVC(np.cos(orient), np.sin(orient), normalizeAngle(orient))
        animationTuple = animationTuple + (qv,)
    elif fishObject == "rings":
        for j in range(N):
            circAll[j].set_edgecolor(circular_colormap(normalizeAngle(orient[j])))
            circAll[j].center = pos[j,0], pos[j,1]
        animationTuple = animationTuple + tuple(circAll)

    time_text.set_text(f"Iter: {i}")

    for j in range(N2):
        circOri[j].center = pos[j,0], pos[j,1]
        circAtt[j].center = pos[j,0], pos[j,1]
    animationTuple += tuple(circOri + circAtt)

    animationTuple += (time_text,)

    # time_text.set_text(f"Iter: {i}, Pol: {comXMove/v0:.2f}i+{comYMove/v0:.2f}j, Ang. vel.: {angU/v0:.2f}")

    # shape = getShape(pos)
    # shape_x, shape_y = shape.exterior.coords.xy
    # plotShape.set_data(shape_x, shape_y)
    # animationTuple += (plotShape,)

    return animationTuple



anim = FuncAnimation(fig, animate, np.arange(1, 300000), interval = 1, blit = True)
plt.tick_params(left = False, right = False , labelleft = False , labelbottom = False, bottom = False)
plt.gca().set_aspect('equal')
plt.show()
