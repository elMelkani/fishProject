#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import sys
sys.path.append("/Volumes/Home Bartololab3/fishProject")

import init_phycalc
from analysisClass import shapeAnalysis
from fishSimulateFunctions import getOrderParameters, makerOrderParameterPlot
from fishTools.fileManagement import REPO_PATH, loadDictFromCSV, writeRowsToCSV, createFolder
from fishTools.fitting import processParameters

pickle.DEFAULT_PROTOCOL = pickle.HIGHEST_PROTOCOL
colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

def readSimData(fName):
    poss= []
    orients = []
    shapes = []
    with open(fName, "rb") as f:
        try:
            while True:
                # _, _, shape = pickle.load(f)
                position, orient, shape = pickle.load(f)
                poss.append(position)
                orients.append(orient)
                shapes.append(shape)
        except EOFError:
            pass
    print(f"Got {len(shapes)} shapes from {fName}")
    return (poss, orients, shapes)

def figureSaver(fig, axes, name):
    fig.savefig(name)
    plt.close(fig)

def makeOrderPlot(path, fig, endIter):
    ax = fig.axes[0] 
    ax.axhline(polarizationThreshold, color=colors[0], linestyle='--')
    ax.axhline(millingThreshold, color=colors[1], linestyle='--')
    ax.axhline(shapeFractionThreshold, color=colors[2], linestyle='--')
    ax.axvline(endIter, color='black', linestyle=':')
    ax.axvline(startIter, color='black', linestyle=':')
    fig.savefig(rf'{path}order.png',dpi = 500, bbox_inches="tight")
    return 1

####CHANGE THESE:
newF = 'may14'
seeds = range(12) # 0 to 11
# seeds = [0,1,2]

runFolder = os.path.join(REPO_PATH, f"simulations/saves/{newF}/")
fileNamePrefix = ""

boolNonFitFig = False

mode = 'normalizedDoubleExp'

modeMin, modeMax = 2, 250

polarizationThreshold = 0.35
millingThreshold = 0.35
shapeFractionThreshold = 0.95

# writeRowsToCSV(f"{runFolder}analyses.csv", [["seed", "startIter", "endIter", "goodness"]], writeMode='a')

params = loadDictFromCSV(f"{runFolder}{fileNamePrefix}params.csv")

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
        poss, orients, shapes = readSimData(f"{path}{seed}.pkl")

        if manualFileExists:
            row = df.iloc[seed]
            finalIter = int(row['endIter'])
            startIter = int(row['startIter'])
        else:
            startIter = 100
            polarizations, millings, shapePercentages = getOrderParameters(np.array(poss), np.array(orients), np.array(shapes))
            with open(f"{path}orders.pkl", "wb") as f: #use ab to append
                allOrders = np.array([polarizations, millings, shapePercentages])
                pickle.dump(allOrders, f)

            for i in range(len(polarizations)):
                if i < startIter:
                    continue
                if polarizations[i] > polarizationThreshold or millings[i] < millingThreshold or shapePercentages[i] < shapeFractionThreshold:
                    finalIter = i
                    break
            print(f"End iterations at {finalIter} for seed {seed} when polarization is {polarizations[finalIter]:.2f}, milling is {millings[finalIter]:.2f}, and shape fraction is {shapePercentages[finalIter]:.2f}.")
            fig = makerOrderParameterPlot(polarizations, millings, shapePercentages)
            makeOrderPlot(path, fig, finalIter)
            writeRowsToCSV(f"{runFolder}analyses.csv", [[seed, startIter, finalIter, 1]], writeMode = 'a')

        shapes = np.array(shapes[startIter:finalIter])

        shapeObject = shapeAnalysis(shapes = shapes, dt = 1) #the effective iterations will be deduced from the shape data
        shapeObject.isClockwise = False #set to False as a hack to get the right sign for the correlation coefficients
        shapeObject.characteristicString = f" [$\\langle r_0 \\rangle = {shapeObject.meanRadius:.2f}$, $T = {int(shapeObject.tSequence[-1])}$ iters]"
        shapeObject.flockSpeed = float(params['v0'])
        shapeObject.computeCorrelations(modeMax)
    
    print(f"With mean radius of {shapeObject.meanRadius:.2f}, we can calculate up to {int(np.pi*shapeObject.meanRadius)} modes") #2*pi*r divided by 2 the length of the fish.
    if mode == 'doubleExp':
        whichZero = 6
        fitModeMin, fitModeMax = 10, shapeObject.modeMax
        fitPowers = [-4, -4, -4, 1, 2, 1, 2] # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
    elif mode == 'normalizedDoubleExp':
        whichZero = 6
        fitModeMin, fitModeMax = 10, shapeObject.modeMax - 10
        fitPowers = [None]*6 # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
    elif mode == 'singleExp':
        whichZero = 4
        fitModeMin, fitModeMax = 5, 100
        fitPowers = [None, None, None] # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
    elif mode == 'normalizedSingleExp':
        whichZero = 4
        fitModeMin, fitModeMax = 5, 100
        fitPowers = [None, None] # guess for powers for the power law of each fitting parameter; None means best one will be chosen.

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
    np.save(f'{path}analysis.npy', shapeObject.prepareAnalysisDict())
        
    path = os.path.join(path, f"{mode}/")
    createFolder(path)
    shapeObject.analyzeCorrelations(whichZero, fitModeMin, fitModeMax, fitPowers, inits=None, mode = mode)

    powerLawFits = [coef*(np.arange(2, shapeObject.modeMax, dtype=float)**power) for coef, power in zip(shapeObject.fitParamsPowerLawCoefs, shapeObject.fitParamsPowers)]
    newInits = np.array(powerLawFits).transpose()
    shapeObject.analyzeCorrelations(whichZero, fitModeMin, fitModeMax, fitPowers, inits = newInits, mode = mode)

    shapeObject.complexExpFitParams = processParameters(shapeObject.complexExpFitParams, "byOmega", mode).copy()
    figureSaver(*shapeObject.figParams(mode), rf'{path}params')
    shapeObject.figAutoCorrelations(path, particularQs = [])
    print(f"Done making plots for {path}")

    analysisDict = shapeObject.prepareFitDict()
    np.save(f'{path}zero{whichZero}_analysis.npy', analysisDict)
    print(f"Saved analysis data to {path}.")