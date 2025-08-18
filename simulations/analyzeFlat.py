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
from fishTools.fileManagement import REPO_PATH, loadDictFromCSV, createFolder, readSimulationPickle
from fishTools.correlation import timeCorrelation
from simulations.analysisClass import shapeAnalysis
from simulations.fishSimulateFunctions import checkUpperBoundary, getUpperBoundary
from fishTools.fitting import processParameters

pickle.DEFAULT_PROTOCOL = pickle.HIGHEST_PROTOCOL
colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

def figureSaver(fig, axes, name):
    fig.savefig(name)
    plt.close(fig)

def doFitByMode(path, mode):
    fitPath = os.path.join(path, f"{mode}/")
    createFolder(fitPath)
    if mode == 'doubleExp':
        whichZero = 6
        fitModeMin, fitModeMax = 10, shapeObject.modeMax
        fitPowers = [-4, -4, -4, 1, 2, 1, 2] # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
    elif mode == 'normalizedDoubleExp':
        whichZero = 5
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
    plt.show()
    figureSaver(fig, axes, rf'{fitPath}params')

    analysisDict = shapeObject.prepareFitDict()
    np.save(f'{fitPath}zero{whichZero}_analysis.npy', analysisDict)
    print(f"Saved analysis data to {fitPath}.")
    pass

####CHANGE THESE:
newF = 'July30Rect'
seeds = [6] # 0 to 11

runFolder = os.path.join(REPO_PATH, f"simulations/savesRect/{newF}/")
fileNamePrefix = ""

boolNonFitFig = True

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
        whichZero = 6
        dict = np.load(f'{path}zero{whichZero}_analysis.npy', allow_pickle=True).item()
        print(f"Loaded analysis data from {path}.")
        shapeObject = shapeAnalysis(shapes = None, correlationData = None, analysisDictionary = dict, dt = 1)
    else:
        poss, _, shapes = readSimulationPickle(f"{path}{seed}.pkl")
        print(f"Done reading file {seed} and got {len(shapes)} shapes")

        if manualFileExists:
            row = df.iloc[seed]
            finalIter = int(row['endIter'])
            startIter = int(row['startIter'])
        else:
            startIter = 50 # clip the first startClip iterations
            finalIter = -1
        shapes = shapes[startIter:finalIter] # clip the first startClip iterations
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
    
    if boolNonFitFig:
        figureSaver(*shapeObject.figPower(), f'{path}power') # * unpacks the tuple returned by figPower
        figureSaver(*shapeObject.figDispersion(normalizeBy = 'area'), f'{path}dispersion_area') # * unpacks the tuple returned by figPower
        figureSaver(*shapeObject.figDispersion(normalizeBy = 'max'), f'{path}dispersion_max')
        ppQs = np.arange(1, modeMax, 2)
        shapeObject.figDispersionSlices(path, normalizeBy = 'max', particularQs = ppQs)

        types = [{'typeName': 'naive', 'fractionToTake':0.5}, {'typeName': 'normalizedWelch', 'nSegments': 8}]
        shapeObject.figDispersionSlices(path, normalizeBy = 'max', particularQs = ppQs, additionalTypes = types)
        figureSaver(*shapeObject.figDispersionParams(), f'{path}dispersion_fits') 

        np.save(f'{path}analysis.npy', shapeObject.prepareAnalysisDict())
        print(f"Saved analysis data to {path}.")

    shapeObject.flockSpeed = float(params['v0'])
    shapeObject.characteristicString = f" [$L_x = {Lx:.2f}$, $T = {int(iterations)}$ iters]"
    shapeObject.meanRadius = Lx/(2*np.pi) # this is a hack to get the right velocity for plotting of params

    doFitByMode(path, 'normalizedDoubleExp')  # 'doubleExp', 'normalizedDoubleExp', 'singleExp', 'normalizedSingleExp'

if __name__ == "__main__":
    pass