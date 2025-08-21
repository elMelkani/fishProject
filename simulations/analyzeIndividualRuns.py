#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy import fft

import sys
sys.path.append("/Volumes/Home Bartololab3/fishProject")

import init_phycalc
from analysisClass import shapeAnalysis
from fishSimulateFunctions import getOrderParameters, makerOrderParameterPlot, checkUpperBoundary, getUpperBoundary
from fishTools.fileManagement import REPO_PATH, loadDictFromCSV, writeRowsToCSV, createFolder, readSimulationPickle, figureSaver
from fishTools.fitting import processParameters
from fishTools.correlation import timeCorrelation

pickle.DEFAULT_PROTOCOL = pickle.HIGHEST_PROTOCOL
colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

####CHANGE THESE:
runType = 'saves' # Options: 'saves' and 'savesRect'
newF = 'may14'
seeds = np.arange(9,12) # 0 to 11
# seeds = [0,1,2]

def makeNiceRoundShapeObject(shapes, speed, modeMax):
    shapeObject = shapeAnalysis(shapes = shapes, dt = 1) #the effective iterations will be deduced from the shape data
    shapeObject.isClockwise = False #set to False as a hack to get the right sign for the correlation coefficients
    shapeObject.characteristicString = f" [$\\langle r_0 \\rangle = {shapeObject.meanRadius:.2f}$, $T = {int(shapeObject.tSequence[-1])}$ iters]"
    shapeObject.flockSpeed = speed
    shapeObject.computeCorrelations(modeMax)
    return shapeObject

def makeNiceFlatShapeObject(poss, shapes, Lx, speed):
    iterations = len(shapes)
    interpolationPoints = 1000

    xArray = np.linspace(0, Lx, interpolationPoints, endpoint=False) 
    yRaw = np.empty((iterations, interpolationPoints))
    previousNice = 0 #index of last shape which had a nice upper boundary
    for i in range(iterations):
        shape = shapes[i]
        if not checkUpperBoundary(shape, Lx):
            print(f"Shape {i} does not have upper boundary, trying again.")
            newPoints, shapePerc = getUpperBoundary(poss[i], Lx, margin = 7, alpha = 0.3)
            if not checkUpperBoundary(newPoints, Lx):
                print("Fail, trying with new alpha.")
                newPoints, shapePerc = getUpperBoundary(poss[i], Lx, margin = 7, alpha = 0.1)
                if not checkUpperBoundary(newPoints, Lx):
                    print("Fail again, skipping this shape.")
                    continue
                else:
                    shape = newPoints
                    previousNice = i
            else:
                shape = newPoints
                previousNice = i
        else:
            previousNice = i
        yRaw[i] = np.interp(xArray, shape[:,0], shape[:,1], period = Lx) #interpolate r(theta) to a array of angles of #interpolationPoints values

    meanShape = np.mean(yRaw, axis=0) #this mean is over time. rRaw has shape (iterations, interpolationPoints).
    meanHeight = np.mean(meanShape) #this mean is over angles
    print(f"Mean height is {meanHeight:.2f}")
    hQs = fft.rfft(yRaw - meanShape, norm='forward') # deviations from the mean as a function of q now rather than theta
    hQs[:,1:] *= 2 #To account for negative frequencies which have the same amplitude because we are dealing with real function.

    print(f"With a horizontal length of {Lx:.2f}, we can calculate up to {int(0.5*Lx)} modes") #Lx divided by 2 the length of the fish.
    modeMax = int(Lx) + 10

    correlations = np.zeros((modeMax, iterations), dtype=complex) #correlations of the height deviations as a function of q and t
    for i in range(modeMax):
        correlations[i] = timeCorrelation(np.conj(hQs[:,i]))
    correlationDevs = np.zeros((modeMax, iterations), dtype=complex)

    shapeObject = shapeAnalysis(correlationData = (correlations, correlationDevs), dt = 1) #the effective iterations will be deduced from the shape data
    shapeObject.isClockwise = False #set to False as a hack to get the right sign for the correlation coefficients
    shapeObject.hQs = hQs.conj() # only needed for welch functions
    shapeObject.flockSpeed = speed
    shapeObject.characteristicString = f" [$L_x = {Lx:.2f}$, $T = {int(iterations)}$ iters]"
    shapeObject.meanRadius = Lx/(2*np.pi) # this is a hack to get the right velocity for plotting of params
    return shapeObject

def doFitByMode(path, mode):
    fitPath = os.path.join(path, f"{mode}/")
    createFolder(fitPath)
    if mode == 'doubleExp':
        whichZero = 6
        fitModeMin, fitModeMax = 10, shapeObject.modeMax
        fitPowers = [-4, -4, -4, 1, 2, 1, 2] # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
    elif mode == 'normalizedDoubleExp':
        whichZero = 6
        fitModeMin, fitModeMax = 10, shapeObject.modeMax - 20
        fitPowers = [None]*6 # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
    elif mode == 'singleExp':
        whichZero = 4
        fitModeMin, fitModeMax = 5, 30
        fitPowers = [None, None, None] # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
    elif mode == 'normalizedSingleExp':
        whichZero = 4
        fitModeMin, fitModeMax = 5, 30
        fitPowers = [None, None] # guess for powers for the power law of each fitting parameter; None means best one will be chosen.

    shapeObject.analyzeCorrelations(whichZero, fitModeMin, fitModeMax, fitPowers, inits = None, mode = mode)
    powerLawFits = [coef*(np.arange(2, shapeObject.modeMax, dtype=float)**power) for coef, power in zip(shapeObject.fitParamsPowerLawCoefs, shapeObject.fitParamsPowers)]
    newInits = np.array(powerLawFits).transpose()
    shapeObject.analyzeCorrelations(whichZero, fitModeMin, fitModeMax, fitPowers, inits = newInits, mode = mode)

    shapeObject.complexExpFitParams = processParameters(shapeObject.complexExpFitParams, "byOmega", mode).copy()
    shapeObject.figAutoCorrelations(fitPath, particularQs = [])

    print(f"Done making plots for {fitPath}")

    fig, axes = shapeObject.figParams(mode)
    # plt.show()
    figureSaver(fig, axes, rf'{fitPath}params')

    analysisDict = shapeObject.prepareFitDict()
    np.save(f'{fitPath}zero{whichZero}_analysis.npy', analysisDict)
    print(f"Saved analysis data to {fitPath}.")
    return analysisDict

# def makeOrderPlot(path, fig, endIter):
#     ax = fig.axes[0] 
#     ax.axhline(polarizationThreshold, color=colors[0], linestyle='--')
#     ax.axhline(millingThreshold, color=colors[1], linestyle='--')
#     ax.axhline(shapeFractionThreshold, color=colors[2], linestyle='--')
#     ax.axvline(endIter, color='black', linestyle=':')
#     ax.axvline(startIter, color='black', linestyle=':')
#     fig.savefig(rf'{path}order.png',dpi = 500, bbox_inches="tight")
#     return 1

runFolder = os.path.join(REPO_PATH, f"simulations/{runType}/{newF}/")
fileNamePrefix = ""

boolNonFitFig = False

# polarizationThreshold = 0.35
# millingThreshold = 0.35
# shapeFractionThreshold = 0.95

# writeRowsToCSV(f"{runFolder}analyses.csv", [["seed", "startIter", "endIter", "goodness"]], writeMode='a')

params = loadDictFromCSV(f"{runFolder}{fileNamePrefix}params.csv")

"""

mode = 'normalizedDoubleExp'
"""

manualFile = f'{runFolder}analysesManual.csv'
if os.path.exists(manualFile):
    df = pd.read_csv(manualFile, sep=',')
    manualFileExists = True
else:
    manualFileExists = False

for seed in seeds:
    path = f"{runFolder}run{seed}/{fileNamePrefix}"
    
    loadFromDict = False
    if loadFromDict: #not preferred 
        # whichZero = 6
        # dict = np.load(f'{path}zero{whichZero}_analysis.npy', allow_pickle=True).item()
        # print(f"Loaded analysis data from {path}.")
        # shapeObject = shapeAnalysis(shapes = None, correlationData = None, analysisDictionary = dict, dt = 1)
        pass
    else:
        poss, _, shapes = readSimulationPickle(f"{path}{seed}.pkl")
        print(f"Done reading file {seed} and got {len(shapes)} shapes")

        if manualFileExists: #preferred method
            row = df.iloc[seed]
            finalIter = int(row['endIter'])
            startIter = int(row['startIter'])
        else:
            # startIter = 100
            # polarizations, millings, shapePercentages = getOrderParameters(np.array(poss), np.array(orients), np.array(shapes))
            # with open(f"{path}orders.pkl", "wb") as f: #use ab to append
            #     allOrders = np.array([polarizations, millings, shapePercentages])
            #     pickle.dump(allOrders, f)

            # for i in range(len(polarizations)):
            #     if i < startIter:
            #         continue
            #     if polarizations[i] > polarizationThreshold or millings[i] < millingThreshold or shapePercentages[i] < shapeFractionThreshold:
            #         finalIter = i
            #         break
            # print(f"End iterations at {finalIter} for seed {seed} when polarization is {polarizations[finalIter]:.2f}, milling is {millings[finalIter]:.2f}, and shape fraction is {shapePercentages[finalIter]:.2f}.")
            # fig = makerOrderParameterPlot(polarizations, millings, shapePercentages)
            # makeOrderPlot(path, fig, finalIter)
            # writeRowsToCSV(f"{runFolder}analyses.csv", [[seed, startIter, finalIter, 1]], writeMode = 'a')
            pass

        shapes = np.array(shapes[startIter:finalIter])
        if runType == 'saves':
            modeMin, modeMax = 2, 250
            shapeObject = makeNiceRoundShapeObject(shapes, float(params['v0']), modeMax)
        elif runType == 'savesRect':
            shapeObject = makeNiceFlatShapeObject(poss, shapes, float(params['Lx']), float(params['v0']))

    print(f"With mean radius of {shapeObject.meanRadius:.2f}, we can calculate up to {int(np.pi*shapeObject.meanRadius)} modes") #2*pi*r divided by 2 the length of the fish.

    if boolNonFitFig:
        # shapeObject.figRawShapes(path)
        figureSaver(*shapeObject.figPower(), f'{path}power') # * unpacks the tuple returned by figPower
        # figureSaver(*shapeObject.figMorphology(), f'{path}morphology') 
        ppQs = np.arange(2, modeMax, 1) #in intervals of 10
        figureSaver(*shapeObject.figDispersion(normalizeBy = 'area'), f'{path}dispersion_area') 
        figureSaver(*shapeObject.figDispersion(normalizeBy = 'max'), f'{path}dispersion_max') 
        figureSaver(*shapeObject.figDispersion(normalizeBy = 'max', type = 'welch'), f'{path}dispersion_welch_max') 
        figureSaver(*shapeObject.figDispersion(normalizeBy = 'area', type = 'welch'), f'{path}dispersion_welch_area') 
        types = [{'typeName': 'naive', 'fractionToTake':0.5}, {'typeName': 'normalizedWelch', 'nSegments': 8}]
        shapeObject.figDispersionSlices(path, normalizeBy = 'max', particularQs = ppQs, additionalTypes = types)
        figureSaver(*shapeObject.figDispersionParams(), f'{path}dispersion_fits') 
        print('Figures saved, now fitting correlations...')

    ppQs = np.arange(2, modeMax, 1)
    types = [{'typeName': 'naive', 'fractionToTake':0.5}, {'typeName': 'normalizedWelch', 'nSegments': 8}]
    shapeObject.figDispersionSlices(path, normalizeBy = 'max', particularQs = ppQs, additionalTypes = types)
    figureSaver(*shapeObject.figDispersionParams(), f'{path}dispersion_fits') 
    np.save(f'{path}analysis.npy', shapeObject.prepareAnalysisDict())

    doFitByMode(path, 'normalizedDoubleExp')  # 'doubleExp', 'normalizedDoubleExp', 'singleExp', 'normalizedSingleExp'
