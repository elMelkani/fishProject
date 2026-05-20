#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import pickle
import os
import seaborn as sns
import pandas as pd
import matplotlib.colors as mcolors
from tqdm import tqdm

import sys
sys.path.append("/Volumes/Home Bartololab3/fishProject")

import init_phycalc
import fishTools.nicePlots as myPlotSpec
from fishSimulateFunctions import normalizeAngle, getOrderParameters, shapePercentageOrderParameter
from fishTools.fileManagement import REPO_PATH, loadDictFromCSV
mpl.use('Agg')  # non-interactive backend

colPal = "hsv" # "hsv" or "icefire"
cmap = sns.color_palette(colPal, as_cmap=True)
# cmap = denis_cyc

# def circular_colormap(value):
#     # Normalize the value to the range [0, 1] with periodicity
#     normalized_value = (value + 2 * np.pi) % (2 * np.pi) / (2 * np.pi)
#     return cmap(normalized_value)

# def colorFromAngle(angles, alpha=1.0):
#     colors = circular_colormap(normalizeAngle(angles))
#     return (*colors[:3], alpha)

def colorsFromAngles(thetas, alpha=1.0, cmap_name='denis_cyc'):
    thetas = np.mod(thetas + np.pi, 2*np.pi)
    t = thetas / (2*np.pi)
    cmap = mpl.colormaps[cmap_name]
    colors = cmap(t)
    colors[:, 3] = alpha
    return colors

def makeVideo(fishObject = None, kinematicInfo = False, showShapes = True, showInteractionZones = True):
    L = float(params['L'])
    N = int(params["N"])

    v0 = float(params['v0'])
    ro = float(params['ro'])
    rr = float(params['rr'])
    ra = float(params['ra'])
    sigma = float(params['sigma'])
    omega = float(params['omega'])
    alpha = float(params['alpha'])

    fig, ax = plt.subplots(constrained_layout=True, figsize=(10, 10))
    ax.set_xlim([0, L])
    ax.set_ylim([0, L])
    plt.tick_params(left = False, right = False , labelleft = False , labelbottom = False, bottom = False)
    ax.set_title(f"N={N}, $v_0=${v0:.2f}, $\\Delta r_o=${ro - rr:.1f}, $\\Delta r_a=${ra - ro:.2f}, $\\sigma=${sigma:.2f}, $\\omega=${omega*180/np.pi:.1f}, $\\alpha=${alpha*180/np.pi:.1f}")
    # ax.set_title(f"N={N}, $\\Delta r_o=${params['ro'] - params['rr']:.1f}, $\\Delta r_a=${params['ra']-params['ro']:.2f}, $\\sigma=${params['sigma']:.2f}, $\\omega=${params['omega']*180/np.pi:.1f}, $\\alpha=${params['alpha']*180/np.pi:.1f}")

    # SET UP OBJECTS TO ANIMATE
    time_text = ax.text(0.02, 0.95, '', transform = ax.transAxes)

    if showShapes:
        plotShape, = ax.plot([], [], 'k-', lw=2)
    if fishObject == "quiver":
        qv = ax.quiver(poss[startIter,:,0], poss[startIter,:,1], np.cos(orients[startIter,:]), np.sin(orients[startIter,:]), normalizeAngle(orients[startIter,:]), clim=[-np.pi, np.pi], cmap=cmap)
    elif fishObject == "rings":
        circAll=[]
        colorsTemp = colorsFromAngles(orients[0,:], alpha=0.5)
        for j in range(N):
            circ = plt.Circle((poss[startIter,j,0],poss[startIter,j,1]), rr/2, edgecolor = colorsTemp[j], linewidth=2, linestyle = 'solid', fill=False)
            circAll.append(ax.add_artist(circ))
    if showInteractionZones:
        N2 = 1
        circAtt = []
        circOri = []
        for i in range(N2):
            circ = plt.Circle((poss[startIter,i,0],poss[startIter,i,1]), ra, facecolor=mcolors.to_rgba('black', alpha=0.4), edgecolor=mcolors.to_rgba('green', alpha=1.0), linestyle = 'dotted', linewidth=1.5, fill=True)
            circAtt.append(ax.add_patch(circ))
            # circ = plt.Circle((poss[startIter,i,0],poss[startIter,i,1]), ro, facecolor=mcolors.to_rgba('blue', alpha=0.1), edgecolor=mcolors.to_rgba('blue', alpha=1.0), linestyle = 'dotted', linewidth=1.5, fill=True)
            # circOri.append(ax.add_artist(circ))

    def init():
        pass

    def animate(i):
        # if i % 10 == 0:  # Print every 10th iteration
            # print(i)
        animationTuple = ()
        orient = orients[startIter + i]
        pos = poss[startIter + i]  # Use the positions from the current iteration
        shape = shapes[startIter + i]
        cos, sin= np.cos(orient), np.sin(orient)

        if kinematicInfo:
            # if startIter + i > startNow and startIter + i < endNow:
            if True:
                recording = '|R'
            else:
                recording = '|'
            time_text.set_text(f"Iter: {i}, Pol: {polarizations[i]:.2f}, Mil.: {millings[i]:.2f}, Shape %: {shapePercentages[i]:.2f}{recording}")
        else:
            time_text.set_text(f"Iter: {i}")
        animationTuple = animationTuple + (time_text,)

        if showShapes:
            _, indexMax = shapePercentageOrderParameter(shape)
            if indexMax is not None: # multiple shapes
                shape = shape.geoms[indexMax]
            shape_x, shape_y = shape.exterior.coords.xy
            plotShape.set_data(shape_x, shape_y)
            animationTuple = animationTuple + (plotShape,)
        
        if fishObject == "quiver":
            qv.set_offsets(pos)
            qv.set_UVC(cos, sin, normalizeAngle(orient))
            animationTuple = animationTuple + (qv,)
        elif fishObject == "rings":
            colorsTemp = colorsFromAngles(orient, alpha=0.5)
            for j in range(N):
                circAll[j].set_edgecolor(colorsTemp[j])
                circAll[j].center = pos[j,0], pos[j,1]
            animationTuple = animationTuple + tuple(circAll)
        
        if showInteractionZones:
            for j in range(N2):
                # circOri[j].center = pos[j,0], pos[j,1]
                circAtt[j].center = pos[j,0], pos[j,1]
            # animationTuple += tuple(circOri + circAtt)
            animationTuple += tuple(circAtt)

        return animationTuple
    iterator = tqdm(np.arange(startIter, endIter - startIter, plotEvery), ascii=True)
    anim = FuncAnimation(fig, animate, iterator, interval = 0.5, blit = True)

    if fishObject is None:
        label = "none"
    else:
        label = fishObject
    anim.save(f"{path}{label}_contour.mp4", writer = 'ffmpeg', fps = 20, dpi = 100, extra_args=['-vcodec', 'libx264', '-preset', 'ultrafast']) 
    # 30 frames per second and dpi = 300 is nice
    return 0

newF = '26may19'
seeds = range(12) # 0 to 11
# seeds = [2,3,4,5,6,7,8,9,10,11] # 2 to 11
# seeds = [8,10]
# seeds = [2]

runFolder = os.path.join(REPO_PATH, f"simulations/saves/{newF}/")
fileNamePrefix = ""

startIter = 0

plotEvery = 10 #plot every nth iteration

params = loadDictFromCSV(f"{runFolder}{fileNamePrefix}params.csv")
# df = pd.read_csv(f'{runFolder}analyses.csv', sep=',')
# if __name__ == '__main__':
# for ind, row in df.iterrows():
for seed in seeds:
    endIter = 200000000
    # seed = int(row['seed'])
    if seed not in seeds:
        continue
    # startNow = int(row['startIter'])
    # endNow = int(row['endIter'])
    path = f"{runFolder}run{seed}/{fileNamePrefix}"
    poss= []
    orients = []
    shapes = []
    counter = 0
    print(f"Reading file for seed {seed} from {path}{seed}.pkl")
    with open(f"{path}{seed}.pkl", "rb") as f:
        try:
            while True:
                position, orient, shape = pickle.load(f)
                poss.append(position)
                orients.append(orient)
                shapes.append(shape)
                counter += 1
                if counter > endIter:
                    break
        except EOFError:
            pass
    print("Done reading file")
    poss = np.array(poss)
    orients = np.array(orients)
    shapes = np.array(shapes)
    endIter = min(endIter, poss.shape[0])  # Ensure we don't exceed the number of iterations available

    polarizations, millings, shapePercentages = getOrderParameters(poss, orients, shapes)

    myPlotSpec.create_cyclic_colormap(num_colors=256)

    makeVideo(fishObject = "quiver", kinematicInfo = True, showShapes = True, showInteractionZones = True)
