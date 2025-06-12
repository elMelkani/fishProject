import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os
import pickle
import seaborn as sns

import init_phycalc
from fishSimulateFunctions import normalizeAngle, polarizationOrderParameter
from fishTools.fileManagement import loadDictFromCSV, REPO_PATH

matplotlib.use('Agg')  # non-interactive backend

cmap=sns.color_palette("icefire", as_cmap=True)

def makeVideo(fishObject = None, kinematicInfo = False, showShapes = True, showInteractionZones = True):
    Lx = float(params["Lx"])
    Ly = float(params['Ly'])
    N = int(params["N"])

    v0 = float(params['v0'])
    ro = float(params['ro'])
    rr = float(params['rr'])
    ra = float(params['ra'])
    sigma = float(params['sigma'])
    omega = float(params['omega'])
    alpha = float(params['alpha'])

    fig, ax= plt.subplots(layout="constrained", figsize = (10, 10*Ly/Lx))
    ax.set_xlim([0, Lx])
    ax.set_ylim([0, Ly])
    ax.set_title(f"N={N}, $v_0=${v0:.1f}, $\\Delta r_o=${ro - rr:.1f}, $\\Delta r_a=${ra - ro:.2f}, $\\sigma=${sigma:.2f}, $\\omega=${omega*180/np.pi:.1f}, $\\alpha=${alpha*180/np.pi:.1f}")
    ax.axhline(y = 10, color='k', linestyle='--')
    plt.tick_params(left = False, right = False , labelleft = False , labelbottom = False, bottom = False)

    time_text = ax.text(0.02, 0.95, '', transform = ax.transAxes)
    if showShapes:
        plotShape, = ax.plot([], [], 'r-', lw=2)
    if fishObject == "quiver":
        qv = ax.quiver(poss[0,:,0], poss[0,:,1], np.cos(orients[0,:]), np.sin(orients[0,:]), normalizeAngle(orients[0,:]), clim=[-np.pi, np.pi], cmap=sns.color_palette("icefire", as_cmap=True))
    elif fishObject == "rings":
        rr = params['rr']
        circAll=[]
        for j in range(N):
            circ = plt.Circle((poss[0,j,0],poss[0,j,1]), rr/2, edgecolor = cmap(normalizeAngle(orients[0,j])), linewidth=2, linestyle = 'solid', alpha=1, fill=False)
            circAll.append(ax.add_artist(circ))
    if showInteractionZones:
        N2 = 1
        circAtt = []
        circOri = []
        for i in range(N2):
            circ = plt.Circle((poss[0,i,0],poss[0,i,1]), ra, color='green', linestyle = 'dotted', fill=False)
            circAtt.append(ax.add_patch(circ))
            circ = plt.Circle((poss[0,i,0],poss[0,i,1]), ro, color='blue', linestyle = 'dotted', fill=False)
            circOri.append(ax.add_artist(circ))

    def init():
        pass

    def animate(i):
        print(i)
        animationTuple = ()
        cos, sin= np.cos(orients[i]), np.sin(orients[i])

        if kinematicInfo:
            pol = polarizationOrderParameter(poss[i], orient)
            time_text.set_text(f"Iter: {i}, Pol: {pol:.2f}")
        else:
            time_text.set_text(f"Iter: {i}")
        animationTuple = animationTuple + (time_text,)

        if showShapes:
            shape = shapes[i]
            plotShape.set_data(shape[:,0], shape[:,1])
            animationTuple = animationTuple + (plotShape,)

        if fishObject == "quiver":
            qv.set_offsets(poss[i])
            qv.set_UVC(cos, sin, normalizeAngle(orients[i]))
            animationTuple = animationTuple + (qv,)
        elif fishObject == "rings":
            for j in range(N):
                circAll[j].set_edgecolor(cmap(normalizeAngle(orients[i,j])))
                circAll[j].center = poss[i,j,0], poss[i,j,1]
            animationTuple = animationTuple + tuple(circAll)
        
        if showInteractionZones:
            for j in range(N2):
                circOri[j].center = poss[i,j,0], poss[i,j,1]
                circAtt[j].center = poss[i,j,0], poss[i,j,1]
            animationTuple += tuple(circOri + circAtt)

        return animationTuple

    # anim = FuncAnimation(fig, animate, np.arange(1, videoIters), interval = 0.5, blit = True, frames=::2) #skip every other frames
    anim = FuncAnimation(fig, animate, np.arange(videoIters), interval = 0.5, blit = True)

    anim.save(f"{REPO_PATH}/contour2.mp4", writer = 'ffmpeg', fps = 20, dpi = 200, extra_args=['-vcodec', 'libx264', '-preset', 'ultrafast']) # 30 frames per second and dpi = 300 is nice
    return 0


iterations = 50000
newF = 'testRect'
folder = os.path.join(REPO_PATH, f"simulations/saves/{newF}/")
seed = 3
fileName = ""
path = f"{folder}run{seed}/{fileName}"

videoIters = 200

params = loadDictFromCSV(f"{folder}/params.csv")

poss= []
orients = []
shapes = []
with open(f"{folder}run{seed}/{fileName}{seed}.pkl", "rb") as f:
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

videoIters = min(videoIters, poss.shape[0])  # Ensure we don't exceed the number of iterations available

makeVideo(fishObject = "quiver", kinematicInfo = False, showShapes = True, showInteractionZones = True)
