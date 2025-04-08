#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import seaborn as sns

# from tqdm import tqdm

from fishSimulateFunctions import normalizeAngle, polarizationOrderParameter, millingOrderParameter

class fishSimulationResult:
    def __init__(self, params, positions = None, orientations = None, shapes = None):

        self.N = params["N"]
        self.L = params["L"]
        self.rr = params["rr"]
        self.ro = params["ro"]
        self.ra = params["ra"]
        self.dt = params["dt"]
        self.v0 = params["v0"]
        self.sigma = params["sigma"]
        self.alpha = params["alpha"]
        self.omega = params["omega"]
        self.iterations = params["iterations"]
        self.alphaParameter = params["alphaParameter"]
        if "seed" in params:
            self.seed = params["seed"]

        if positions is not None:
            self.poss = positions
        if orientations is not None:
            self.orients = orientations
        if shapes is not None:
            self.shapes = shapes

    def makeVideo(self, savePath, **kwargs):
        
        L = self.L
        N = self.N
        poss =self.poss
        orients = self.orients
        shapes = self.shapes

        #Plotting options:
        showShapes = False
        fishObject = None
        kinematicInfo = False
        videoIters = self.iterations
        fps = 20
        dpi = 100
        interval = 0.5
        for k, val in kwargs.items():
            if k == "showShapes":
                showShapes = val
            if k == "fishObject":
                fishObject = val
            if k == "kinematicInfo":
                kinematicInfo = val
            if k == "videoIters":
                videoIters = val
            if k == "fps":
                fps = val
            if k == "dpi":
                dpi = val
            if k == "interval":
                interval = val
            
        fig, ax = plt.subplots( constrained_layout=True, figsize=(10, 10))
        ax.set_xlim([0, L])
        ax.set_ylim([0, L])
        ax.set_title(f"N={self.N}, $\\Delta r_o=${self.ro - self.rr:.1f}, $\\Delta r_a=${self.ra - self.ro:.2f}, $\\sigma=${self.sigma:.2f}, $\\omega=${self.omega*180/np.pi:.1f}, $\\alpha=${self.alpha*180/np.pi:.1f}")

        time_text = ax.text(0.02, 0.95, '', transform = ax.transAxes)

        if showShapes:
            plotShape, = ax.plot([], [], 'r-', lw=2)
        if fishObject == "quiver":
            qv = ax.quiver(poss[0,:,0], poss[0,:,1], np.cos(orients[0,:]), np.sin(orients[0,:]), normalizeAngle(orients[0,:]), clim=[-np.pi, np.pi], cmap=sns.color_palette("icefire", as_cmap=True))
        elif fishObject == "rings":
            rr = self.rr
            circAll=[]
            for j in range(N):
                circ = plt.Circle((poss[0,j,0],poss[0,j,1]), rr/2, edgecolor=circular_colormap(normalizeAngle(orients[0,j])), linewidth=2, linestyle = 'solid', alpha=1, fill=False)
                circAll.append(ax.add_artist(circ))

        def init():
            pass

        def animate(i):
            print(i)
            animationTuple = ()
            
            if kinematicInfo:
                pol = polarizationOrderParameter(poss[i], orients[i])
                mil = millingOrderParameter(poss[i] - L/2, orients[i])
                time_text.set_text(f"Iter: {i}, Pol: {pol:.2f}, Mil: {mil:.2f}")
            else:
                time_text.set_text(f"Iter: {i}")
            animationTuple = animationTuple + (time_text,)

            if showShapes:
                if shapes[i].geom_type == 'MultiPolygon': #two polygons detected, normally type is 'Polygon'
                    print(f"Contour breaks into several polygons at iteration {i}")
                    largest = max(shapes[i].geoms, key=lambda p: p.area)
                    shape_x, shape_y = largest.exterior.coords.xy
                else:
                    shape_x, shape_y = shapes[i].exterior.coords.xy
                plotShape.set_data(shape_x, shape_y)
                animationTuple = animationTuple + (plotShape,)

            if fishObject == "quiver":
                cos, sin= np.cos(orients[i]), np.sin(orients[i])
                qv.set_offsets(poss[i])
                qv.set_UVC(cos, sin, normalizeAngle(orients[i]))
                animationTuple = animationTuple + (qv,)
            elif fishObject == "rings":
                for j in range(N):
                    circAll[j].set_edgecolor(circular_colormap(normalizeAngle(orients[i,j])))
                    circAll[j].center = poss[i,j,0], poss[i,j,1]
                animationTuple = animationTuple + tuple(circAll)

            return animationTuple

        # fig.tight_layout()
        plt.tick_params(left = False, right = False , labelleft = False , labelbottom = False, bottom = False)
        anim = FuncAnimation(fig, animate, np.arange(1, videoIters), interval = interval, blit = True)
        #plt.show()

        if fishObject is None:
            label = "none"
        else:
            label = fishObject
        anim.save(f"{savePath}_{label}.mp4", writer = 'ffmpeg', fps = fps, dpi = dpi) # 30 frames per second and dpi = 300 is nice
        return 0

cmap = sns.color_palette("icefire", as_cmap=True)
def circular_colormap(value):
    # Normalize the value to the range [0, 1] with periodicity
    normalized_value = (value + 2 * np.pi) % (2 * np.pi) / (2 * np.pi)
    return cmap(normalized_value)