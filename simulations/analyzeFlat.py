#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy import fft

# import sys
# print(sys.path)

# import os
# print("PYTHONPATH =", os.environ.get("PYTHONPATH"))

import init_phycalc
from fishTools.fileManagement import REPO_PATH, loadDictFromCSV, writeRowsToCSV, createFolder
from fishTools.correlation import timeCorrelation
from simulations.analysisClass import shapeAnalysis
from simulations.fishSimulateFunctions import checkUpperBoundary, makerOrderParameterPlot

pickle.DEFAULT_PROTOCOL = pickle.HIGHEST_PROTOCOL
colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

def figureSaver(fig, axes, name):
    fig.savefig(name)
    plt.close(fig)

# def makeOrderPlot(path, fig, endIter):
#     ax = fig.axes[0] 
#     ax.axhline(polarizationThreshold, color=colors[0], linestyle='--')
#     ax.axhline(millingThreshold, color=colors[1], linestyle='--')
#     ax.axhline(shapeFractionThreshold, color=colors[2], linestyle='--')
#     ax.axvline(endIter, color='black', linestyle=':')
#     ax.axvline(startClip, color='black', linestyle=':')
#     fig.savefig(rf'{path}order.png',dpi = 500, bbox_inches="tight")
#     return 1

####CHANGE THESE:
newF = 'testRectSmall'
seeds = [2] # 0 to 11

runFolder = os.path.join(REPO_PATH, f"simulations/savesRect/{newF}/")
fileNamePrefix = ""

boolNonFitFig = True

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

# writeRowsToCSV(f"{runFolder}analyses.csv", [["seed", "startIter", "endIter", "goodness"]], writeMode='a')
params = loadDictFromCSV(f"{runFolder}{fileNamePrefix}params.csv")
Lx = float(params['Lx'])

manualFile = f'{runFolder}analysesManual.csv'
if os.path.exists(manualFile):
    df = pd.read_csv(manualFile, sep=',')
    manualFileExists = True
else:
    manualFileExists = False

for seed in seeds:
    path = f"{runFolder}run{seed}/{fileNamePrefix}"
    
    loadFromDict = False
    if loadFromDict:
        dict = np.load(f'{path}zero{whichZero}_analysis.npy', allow_pickle=True).item()
        print(f"Loaded analysis data from {path}.")
        shapeObject = shapeAnalysis(shapes = None, correlationData = None, analysisDictionary = dict, dt = 1)
    else:
        startClip = 50 # clip the first startClip iterations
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

        # if manualFileExists:
        #     row = df.iloc[seed]
        #     finalIter = int(row['endIter'])
        # else:
        #     polarizations, millings, shapePercentages = getOrderParameters(np.array(poss), np.array(orients), np.array(shapes))
        #     with open(f"{path}orders.pkl", "wb") as f: #use ab to append
        #         allOrders = np.array([polarizations, millings, shapePercentages])
        #         pickle.dump(allOrders, f)

        #     for i in range(len(polarizations)):
        #         if i < startClip:
        #             continue
        #         if polarizations[i] > polarizationThreshold or millings[i] < millingThreshold or shapePercentages[i] < shapeFractionThreshold:
        #             finalIter = i
        #             break
        #     print(f"End iterations at {finalIter} for seed {seed} when polarization is {polarizations[finalIter]:.2f}, milling is {millings[finalIter]:.2f}, and shape fraction is {shapePercentages[finalIter]:.2f}.")
        #     fig = makerOrderParameterPlot(polarizations, millings, shapePercentages)
        #     makeOrderPlot(path, fig, finalIter)
        #     writeRowsToCSV(f"{runFolder}analyses.csv", [[seed, startClip, finalIter, 1]], writeMode = 'a')
        finalIter = -1
        shapes = np.array(shapes[startClip:finalIter])

        iterations = shapes.shape[0]
        interpolationPoints = 1000

        xArray = np.linspace(0, Lx, interpolationPoints, endpoint=False) 
        yRaw = np.empty((iterations, interpolationPoints))
        for i in range(iterations):
            shape = shapes[i]
            if not checkUpperBoundary(shape, Lx):
                print(f"Shape {shape} does not have upper boundary, skipping.")
            yRaw[i] = np.interp(xArray, shape[:,0], shape[:,1], period = Lx) #interpolate r(theta) to a array of angles of #interpolationPoints values

        meanShape = np.mean(yRaw, axis=0) #this mean is over time. rRaw has shape (iterations, interpolationPoints).
        meanHeight = np.mean(meanShape) #this mean is over angles
        print(f"Mean height is {meanHeight:.2f}")
        hQs = fft.rfft(yRaw - meanShape, norm='forward') # deviations from the mean as a function of q now rather than theta
        hQs[:,1:] *= 2 #To account for negative frequencies which have the same amplitude because we are dealing with real function.

        print(f"With a horizontal length of {Lx:.2f}, we can calculate up to {int(np.pi*Lx)} modes")
        modeMax = 150

        correlations = np.zeros((modeMax, shapes.shape[0]), dtype=complex) #correlations of the height deviations as a function of q and t
        for i in range(modeMax):
            correlations[i] = timeCorrelation(np.conj(hQs[:,i]))
        correlationDevs = np.zeros((modeMax, shapes.shape[0]), dtype=complex) 

        shapeObject = shapeAnalysis(correlationData = (correlations, correlationDevs), dt = 1) #the effective iterations will be deduced from the shape data
        shapeObject.isClockwise = False #set to False as a hack to get the right sign for the correlation coefficients
    
    
    if boolNonFitFig:
        figureSaver(*shapeObject.figPower(), f'{path}power') # * unpacks the tuple returned by figPower
        shapeObject.figDispersion(path, normalizeBy = 'area', particularQs = [])
        shapeObject.figDispersion(path, normalizeBy = 'max', particularQs = np.arange(2, fitModeMax, 3))
        print('Figures saved, now fitting correlations...')
    
    break
        
    path = os.path.join(path, f"{mode}/")
    createFolder(path)
    shapeObject.analyzeCorrelations(whichZero, fitModeMin, fitModeMax, fitPowers, inits=None, mode = mode)

    powerLawFits = [coef*(np.arange(2, shapeObject.modeMax, dtype=float)**power) for coef, power in zip(shapeObject.fitParamsPowerLawCoefs, shapeObject.fitParamsPowers)]
    newInits = np.array(powerLawFits).transpose()
    shapeObject.analyzeCorrelations(whichZero, fitModeMin, fitModeMax, fitPowers, inits = newInits, mode = mode)

    if mode == 'doubleExp':
        shapeObject.figParams(path, float(params['v0']), zoom = False)
        shapeObject.figParams(path, float(params['v0']), zoom = True)
    elif mode == 'singleExp':
        figureSaver(*shapeObject.figParamsSingle(float(params['v0'])), f'{path}paramsSingle') 

    shapeObject.figAutoCorrelations(path, particularQs = [])
    print(f"Done making plots for {path}")

    analysisDict = shapeObject.prepareAnalysisDict()
    np.save(f'{path}zero{whichZero}_analysis.npy', analysisDict)
    print(f"Saved analysis data to {path}.")

if __name__ == "__main__":
    print(5)  # or your code entry point