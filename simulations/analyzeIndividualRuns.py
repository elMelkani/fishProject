#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import pickle
from matplotlib import figure
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import init_phycalc
from analysisClass import shapeAnalysis
from fishSimulateFunctions import getOrderParameters, makerOrderParameterPlot
from fishTools.fileManagement import REPO_PATH, loadDictFromCSV, writeRowsToCSV, createFolder

pickle.DEFAULT_PROTOCOL = pickle.HIGHEST_PROTOCOL
colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

def figureSaver(fig, axes, name):
    fig.savefig(name)
    plt.close(fig)

def makeOrderPlot(path, fig, endIter):
    ax = fig.axes[0] 
    ax.axhline(polarizationThreshold, color=colors[0], linestyle='--')
    ax.axhline(millingThreshold, color=colors[1], linestyle='--')
    ax.axhline(shapeFractionThreshold, color=colors[2], linestyle='--')
    ax.axvline(endIter, color='black', linestyle=':')
    ax.axvline(startClip, color='black', linestyle=':')
    fig.savefig(rf'{path}order.png',dpi = 500, bbox_inches="tight")
    return 1

####CHANGE THESE:
newF = 'may14'
seeds = range(12) # 0 to 11
# seeds = [0,1,2]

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

loadParams = True
writeRowsToCSV(f"{runFolder}analyses.csv", [["seed", "startIter", "endIter", "goodness"]], writeMode='a')
if loadParams:
    params = loadDictFromCSV(f"{runFolder}{fileNamePrefix}params.csv")
else:
    iterations = 50000
    N = 20000
    params = {
    "rr": 1.0, #radius of repulsion zone
    "ro": 6.0, #radius of orientation zone
    "ra": 6.05, #radius of attraction zone
    "dt": 1.0,
    "v0": 0.1, #should always be smaller than rr/dt
    "sigma": 0.15, #strength of noise
    "alpha": np.pi*250/180, #field of perception
    "omega": np.pi*20/180, #max turning speed in radians per unit time
    "L": 2*np.sqrt(N), # twice times the diameter of 100% efficiently packed disks. Increased by 10% to provide more margin for error.
    "N": N,
    "iterations": iterations,
    "alphaParameter": 0.3
    }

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

        if manualFileExists:
            row = df.iloc[seed]
            finalIter = int(row['endIter'])
        else:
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
            fig = makerOrderParameterPlot(polarizations, millings, shapePercentages)
            makeOrderPlot(path, fig, finalIter)
            writeRowsToCSV(f"{runFolder}analyses.csv", [[seed, startClip, finalIter, 1]], writeMode = 'a')

        shapes = np.array(shapes[startClip:finalIter])

        shapeObject = shapeAnalysis(shapes = shapes, dt = 1) #the effective iterations will be deduced from the shape data
        shapeObject.isClockwise = False #set to False as a hack to get the right sign for the correlation coefficients
        shapeObject.characteristicString = f" [$\\langle r_0 \\rangle = {shapeObject.meanRadius:.2f}$, $T = {int(shapeObject.tSequence[-1])}$ iters]"
        shapeObject.computeCorrelations(modeMax)
    
    print(f"With mean radius of {shapeObject.meanRadius:.2f}, we can calculate up to {int(np.pi*shapeObject.meanRadius)} modes")
    if boolNonFitFig:
        shapeObject.figRawShapes(path)
        shapeObject.figMeanShape(path)
        figureSaver(*shapeObject.figPower(), f'{path}power') # * unpacks the tuple returned by figPower
        figureSaver(*shapeObject.figMorphology(), f'{path}morphology') 
        shapeObject.figDispersion(path, normalizeBy = 'area', particularQs = [])
        shapeObject.figDispersion(path, normalizeBy = 'max', particularQs = np.arange(2, fitModeMax, 3))
        print('Figures saved, now fitting correlations...')
        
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