#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import pickle
import seaborn as sns
from computeFish import normalizeAngle

cmap=sns.color_palette("icefire", as_cmap=True)
def circular_colormap(value):
    # Normalize the value to the range [0, 1] with periodicity
    normalized_value = (value + 2 * np.pi) % (2 * np.pi) / (2 * np.pi)
    return cmap(normalized_value)

def makeVideo(fishObject = None, kinematicInfo = False, showShapes = True):
    L = params["L"]
    v0 = params["v0"]

    fig, ax = plt.subplots(constrained_layout=True, figsize=(10, 10))
    ax.set_xlim([0, L])
    ax.set_ylim([0, L])
    ax.set_title(f"N={N}, $\\Delta r_o=${params['ro'] - params['rr']:.1f}, $\\Delta r_a=${params['ra']-params['ro']:.2f}, $\\sigma=${params['sigma']:.2f}, $\\omega=${params['omega']*180/np.pi:.1f}, $\\alpha=${params['alpha']*180/np.pi:.1f}")

    time_text = ax.text(0.02, 0.95, '', transform = ax.transAxes)

    if showShapes:
        plotShape, = ax.plot([], [], 'r-', lw=2)
    if fishObject == "quiver":
        qv = ax.quiver(poss[0,:,0], poss[0,:,1], np.cos(orients[0,:]), np.sin(orients[0,:]), normalizeAngle(orients[0,:]), clim=[-np.pi, np.pi], cmap=sns.color_palette("icefire", as_cmap=True))
    elif fishObject == "rings":
        rr = params['rr']
        circAll=[]
        for j in range(N):
            circ = plt.Circle((poss[0,j,0],poss[0,j,1]), rr/2, edgecolor=circular_colormap(normalizeAngle(orients[0,j])), linewidth=2, linestyle = 'solid', alpha=1, fill=False)
            circAll.append(ax.add_artist(circ))

    def init():
        pass

    def animate(i):
        print(i)
        animationTuple = ()
        cos, sin= np.cos(orients[i]), np.sin(orients[i])

        if kinematicInfo:
            comXMove = v0*np.sum(cos)/N
            comYMove = v0*np.sum(sin)/N
            angU = np.sum(cos*(poss[i,:,1]-L/2) - sin*(poss[i,:,0]-L/2))/N
            time_text.set_text(f"Iter: {i}, Pol: {comXMove/v0:.2f}x+{comYMove/v0:.2f}y, Ang. vel.: {angU/v0:.2f}")
        else:
            time_text.set_text(f"Iter: {i}")
        animationTuple = animationTuple + (time_text,)

        if showShapes:
            shape = shapes[i]
            shape_x, shape_y = shape.exterior.coords.xy
            plotShape.set_data(shape_x, shape_y)
            animationTuple = animationTuple + (plotShape,)

        if fishObject == "quiver":
            qv.set_offsets(poss[i])
            qv.set_UVC(cos, sin, normalizeAngle(orients[i]))
            animationTuple = animationTuple + (qv,)
        elif fishObject == "rings":
            for j in range(N):
                circAll[j].set_edgecolor(circular_colormap(normalizeAngle(orients[i,j])))
                circAll[j].center = poss[i,j,0], poss[i,j,1]
            animationTuple = animationTuple + tuple(circAll)

        return animationTuple

    plt.tick_params(left = False, right = False , labelleft = False , labelbottom = False, bottom = False)
    anim = FuncAnimation(fig, animate, np.arange(1, videoIters), interval = 0.5, blit = True)
    #plt.show()

    if fishObject is None:
        label = "none"
    else:
        label = fishObject
    anim.save(f"../saves/{folder}{filename}_{label}_contour.mp4", writer = 'ffmpeg', fps = 20, dpi = 100) # 30 frames per second and dpi = 300 is nice
    return 0

iters = 10000
N = 18000
seed = 21
folder = 'ro9_ra0.03_noisy'

filename = f"Iters{iters}_N{N}_Seed{seed}"
folder = ''
videoIters = iters

with open(f"../saves/{folder}Params_{filename}.pkl", 'rb') as file:
    params = pickle.load(file)

poss= []
orients = []
shapes = []
with open(f"../saves/{folder}{filename}.pkl", "rb") as f:
    try:
        while True:
            # Load each object until EOFError is raised
            position, orient, shape = pickle.load(f)
            poss.append(position)
            orients.append(orient)
            shapes.append(shape)
    except EOFError:
        pass
print("Done reading file")
poss = np.array(poss)
orients = np.array(orients)

makeVideo(fishObject = "rings", kinematicInfo = False, showShapes = True)
