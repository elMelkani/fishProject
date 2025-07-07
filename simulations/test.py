import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

from analysisClass import shapeAnalysis
from fishTools.fileManagement import REPO_PATH, loadDictFromCSV
from fishSimulateFunctions import getOrderParameters, makerOrderParameterPlot
from fishTools.fitting import getNParams

pickle.DEFAULT_PROTOCOL = pickle.HIGHEST_PROTOCOL

newF = 'may14'
seed = 10

runFolder = os.path.join(REPO_PATH, f"simulations/saves/{newF}/")
fileNamePrefix = ""

boolNonFitFig = False

mode = 'doubleExp'
if mode == 'doubleExp':
    whichZero = 6
    fitModeMin, fitModeMax = 10, 130
    fitPowers = [-4, -4, -4, 1, 2, 1, 2] # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
elif mode == 'singleExp':
    whichZero = 4
    fitModeMin, fitModeMax = 5, 130
    fitPowers = [None, None, None] # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
modeMin, modeMax = 2, 250

polarizationThreshold = 0.35
millingThreshold = 0.35
shapeFractionThreshold = 0.95

params = loadDictFromCSV(f"{runFolder}{fileNamePrefix}params.csv")

path = f"{runFolder}run{seed}/{fileNamePrefix}"
    
loadFromDict = False
if loadFromDict:
    dict = np.load(f'{path}zero{whichZero}_analysis.npy', allow_pickle=True).item()
    print(f"Loaded analysis data from {path}.")
    shapeObject = shapeAnalysis(shapes = None, correlationData = None, analysisDictionary = dict, dt = 1)
else:
    startClip = 100 # clip the first 100 iterations and the last 200 iterations
    poss= []
    orients = []
    shapes = []
    with open(f"{path}{seed}.pkl", "rb") as f:
        try:
            while True:
                # _, _, shape = pickle.load(f)
                position, orient, shape = pickle.load(f)
                poss.append(position)
                orients.append(orient)
                shapes.append(shape)
        except EOFError:
            pass
    print(f"Done reading file {seed} and got {len(shapes)} shapes")

    polarizations, millings, shapePercentages = getOrderParameters(np.array(poss), np.array(orients), np.array(shapes))
    with open(f"{path}orders.pkl", "wb") as f: #use ab to append
        allOrders = np.array([polarizations, millings, shapePercentages])
        pickle.dump(allOrders, f)

    for i in range(len(polarizations)):
        if i < startClip:
            continue
        if polarizations[i] > polarizationThreshold or millings[i] < millingThreshold or shapePercentages[i] < shapeFractionThreshold:
            finalIter = i
            break
    print(f"End iterations at {finalIter} for seed {seed} when polarization is {polarizations[finalIter]:.2f}, milling is {millings[finalIter]:.2f}, and shape fraction is {shapePercentages[finalIter]:.2f}.")

    shapes = np.array(shapes[startClip:finalIter])

    shapeObject = shapeAnalysis(shapes = shapes, dt = 1) #the effective iterations will be deduced from the shape data
    shapeObject.isClockwise = False #set to False as a hack to get the right sign for the correlation coefficients
    shapeObject.prepareForPlot()
    shapeObject.computeCorrelations(modeMax)
    shapeObject.flockSpeed = float(params['v0'])

print(f"With mean radius of {shapeObject.meanRadius:.2f}, we can calculate up to {int(np.pi*shapeObject.meanRadius)} modes")

mode = 'singleExp'
nParams = getNParams(mode)
whichZero = 6
fitModeMin = 2
fitModeMax = shapeObject.modeMax
fitPowers = [None]*nParams
shapeObject.analyzeCorrelations(whichZero, fitModeMin, fitModeMax, fitPowers, inits=None, mode=mode)

fig, axes = shapeObject.figParamsGeneral(mode)

plt.show()