#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

from tqdm import tqdm

from analysisClass import shapeAnalysis
from fishSimulateFunctions import getOrderParameters, makerOrderParameterPlot

import init_phycalc
from fishTools.fileManagement import REPO_PATH, loadDictFromCSV

pickle.DEFAULT_PROTOCOL = pickle.HIGHEST_PROTOCOL
colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

def makeOrderPlot(path, fig, endIter):
    ax = fig.axes[0] 
    ax.axhline(polarizationThreshold, color=colors[0], linestyle='--')
    ax.axhline(millingThreshold, color=colors[1], linestyle='--')
    ax.axhline(shapeFractionThreshold, color=colors[2], linestyle='--')
    ax.axvline(endIter, color='black', linestyle=':')

    fig.savefig(rf'{path}order.png',dpi = 500, bbox_inches="tight")
    return 1


iterations = 50000
####CHANGE THESE:
newF = 'may19'
seeds = range(12) # 0 to 11
# finalIter = 16000 # get from order plot
###
runFolder = os.path.join(REPO_PATH, f"simulations/saves/{newF}/")
fileNamePrefix = ""


modeMin, modeMax = 2, 250
qArray = np.arange(modeMin, modeMax, dtype=float)
whichZero = 6
fitModeMin, fitModeMax = 8, 130
fitPowers = [-4, -2, 0, 1, 2, 1, 2] #guesses for the powers for the power law of each fitting parameter

polarizationThreshold = 0.5
millingThreshold = 0.35
shapeFractionThreshold = 0.95

loadParams = True
for seed in seeds:
    path = f"{runFolder}run{seed}/{fileNamePrefix}"
    if loadParams:
        params = loadDictFromCSV(f"{runFolder}{fileNamePrefix}params.csv")
    else:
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
            if polarizations[i] > polarizationThreshold or millings[i] < millingThreshold or shapePercentages[i] < shapeFractionThreshold:
                finalIter = i
                break
        print(f"End iterations at {finalIter} for seed {seed} when polarization is {polarizations[finalIter]:.2f}, milling is {millings[finalIter]:.2f}, and shape fraction is {shapePercentages[finalIter]:.2f}.")
        fig = makerOrderParameterPlot(polarizations, millings, shapePercentages)
        makeOrderPlot(path, fig, finalIter)

        # fig.show()

        # if len(shapes) < 1500:
            # print(f"Not enough data in file {seed}")
        # if len(shapes) == iterations:
            # shapes = np.array(shapes[startClip:]) # do not clip the end because run was successful
        # else:
        shapes = np.array(shapes[startClip:finalIter])

        shapeObject = shapeAnalysis(shapes = shapes, dt = 1) #the effective iterations will be deduced from the shape data
        shapeObject.isClockwise = False #set to False as a hack to get the right sign for the correlation coefficients
        shapeObject.computeCorrelations(modeMax)

    flockSpeed = float(params['v0'])/shapeObject.meanRadius
    print(f"With mean radius of {shapeObject.meanRadius:.2f}, we can calculate up to {int(np.pi*shapeObject.meanRadius)} modes")

    shapeObject.analyzeCorrelations(modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, inits = None ) 

    powerLawFits = [coef*(np.arange(1, modeMax, dtype=float)**power) for coef, power in zip(shapeObject.fitParamsPowerLawCoefs, shapeObject.fitParamsPowers)]
    newInits = np.array(powerLawFits).transpose()
    shapeObject.analyzeCorrelations(modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, inits = newInits )  #use better initial conditions

    shapeObject.meanShapeAnalysis(path)
    shapeObject.figPower(path, qArray)
    shapeObject.figParams(path, qArray, flockSpeed, zoom = False)
    shapeObject.figParams(path, qArray, flockSpeed, zoom = True)
    shapeObject.figDispersion(path, qArray, particularQs = np.arange(2, fitModeMax, 3))
    shapeObject.figAutoCorrelations(path, qArray, particularQs = [])
    print(f"Done making plots for {path}")

    analysisDict = shapeObject.prepareAnalysisDict()

    np.save(f'{path}zero{whichZero}_analysis.npy', analysisDict)
    print(f"Saved analysis data to {path}.")