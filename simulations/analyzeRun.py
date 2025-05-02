#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# %% 
from sys import platform
import os
import pickle
from multiprocessing import Pool

import numpy as np
import matplotlib.pyplot as plt

from tqdm import tqdm
import csv
from scipy.stats import linregress

from simulationClass import fishSimulation
from simulationResultClass import fishSimulationResult
from analysisClass import shapeAnalysis

import init_phycalc
from fishTools.fitting import processParameters, fitPowerLaw
from fishTools.fileManagement import createFolder, REPO_PATH

pickle.DEFAULT_PROTOCOL = pickle.HIGHEST_PROTOCOL
plt.rcParams['savefig.dpi'] = 300  #500 is nice
plt.rcParams['savefig.format'] = 'jpeg' #jpeg is much faster, png is less compressed
plt.ioff() #turn off interactive mode
figSize = (8.0, 4.5)

#TODO: instead of success return the ending iteration. keep array of start and ends. make average out of all even those that failed.

def combineData(correlations):
    """
    Input: Correlations is a list of nRealizations number of np arrays of shape (nModes, iters) where iters is different for each realization.
    nRealizations here maybe reduced if some runs were too short.
    Combine arrays of different lengths by calculating the mean and standard deviation for each index across all arrays.
    """
    #TODO: Move to fishtools. Make test file to plot to check if it works well
    maxCols = max(arr.shape[1] for arr in correlations)
    means = []
    stds = []

    for col in range(maxCols):
        # Collect slices from all arrays that have this column
        colValues = np.array([arr[:, col] for arr in correlations if arr.shape[1] > col])

        # Compute mean and std along axis=0 (across arrays)
        meanCol = np.mean(colValues, axis=0)
        stdColReal = np.std(colValues.real, axis=0, ddof=1 if colValues.shape[0] > 1 else 0)
        stdColImag = np.std(colValues.imag, axis=0, ddof=1 if colValues.shape[0] > 1 else 0)
        # we use ddof=1 for sample std deviation, but if only one realization, we set it to 0

        means.append(meanCol)
        stds.append(stdColReal + 1j*stdColImag)  # Combine real and imaginary stds. In this way of calculating std we are taking real and imag parts to be independent.
    
    meanCorrelationPerQ = np.stack(means, axis=1) #shape = (nModes, maxCols)
    deviationPerQ = np.stack(stds, axis=1) #shape = (nModes, maxCols)
    return meanCorrelationPerQ, deviationPerQ

saveFile = True
if platform=='darwin': #mac
    numRealizations = 12
    nProcesses = min(numRealizations, 8)
else:
    numRealizations = 16
    nProcesses = min(numRealizations, 25)
    saveFile = True

N = 20000
iterations = 15000
print(f"N: {N} & iters: {iterations}")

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

newF = 'test'
folder = os.path.join(REPO_PATH, f"simulations/saves/{newF}/")
createFolder(folder) #makes folder only if it does not already exist


# fileName = f"N{N}_i{iterations}"
fileName = ""

endClip = 200 # clip the last 200 iterations
startClip = 100 # clip the first 100 iterations

    

""" #to load params
with open(f"{folder}{fileName}params.csv", 'r') as f:
    reader = csv.reader(f)
    keys = next(reader)  # Read the first row as keys
    values = next(reader)  # Read the second row as values
    params = dict(zip(keys, values))
"""
skipTheseSeeds = []
"""
shapeAnalysisObjects = []
for seed in range(1):
    shapes = []
    with open(f"{folder}run{seed}/{fileName}{seed}.pkl", "rb") as f:
        try:
            while True:
                # Load each object until EOFError is raised
                position, orient, shape = pickle.load(f)
                shapes.append(shape)
        except EOFError:
            pass
    if len(shapes) < 1500:
        print(f"Not enough data in file {seed}")
        continue
    if len(shapes) == iterations:
        shapes = np.array(shapes[startClip:]) # do not clip the end because run was successful
    else:
        shapes = np.array(shapes[startClip:len(shapes) - endClip])
    shapeAnalysisObjects.append(shapeAnalysis(shapes, dt = 1)) #the analysis object will automatically deduce the iterations from the shape data
    print(f"Done reading file {seed}")

radii = [analysisObject.computeShapeDeviations() for analysisObject in shapeAnalysisObjects]
meanRadius = np.mean(radii)
flockSpeed = params['v0']/meanRadius
print(f"With mean radius of {meanRadius:.2f}, we can calculate up to {int(2*np.pi*meanRadius)} modes")
"""

modeMin, modeMax = 2, 150
qArray = np.arange(modeMin, modeMax, dtype=float)
whichZero = 6
fitModeMin = 20
fitModeMax = 80
fitPowers = [-4, -2, 0, 1, 2, 1, 2] #powers for the power law of each fitting parameter

#Create mean object and perform analysis for mean object
# correlations = [analysisObject.computeCorrelations(modeMax) for analysisObject in shapeAnalysisObjects] #"shape" = (nRealizations, nModes, iters) where iters is different for each realization
# meanCorrelationPerQ, deviationPerQ = combineData(correlations) #both are shape = (nModes, maxIters)

# meanShapeAnalysis = shapeAnalysis()
# meanShapeAnalysis.meanRadius = meanRadius #the only information from real space
# meanShapeAnalysis.buildFromCorrelations(meanCorrelationPerQ, deviationPerQ, modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, dt = 1) #deduces maxIters from the shape of the correlation array
# print("Mean object built")

# powerLawFits = [coef*(np.arange(1, modeMax, dtype=float)**power) for coef, power in zip(meanShapeAnalysis.fitParamsPowerLawCoefs, fitPowers)]
# newInits = np.array(powerLawFits).transpose()
# meanShapeAnalysis.buildAfterCorrelations(modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, inits = newInits )  #use better initial conditions
# analysisDict = meanShapeAnalysis.prepareAnalysisDict()

# createFolder(f'{folder}average')
# path = f"{folder}average/{fileName}"
# makeAllAnalysisPlots(path, analysisDict)

# %% 
#Now for each individual run


indexLoop = 0
print(f"Analyzing run {indexLoop}")
path = f"{folder}run{indexLoop}/{fileName}"
"""
shapeAnalysisObjects[indexLoop].buildAfterCorrelations(modeMax, whichZero, fitModeMin, fitModeMax, fitPowers)
powerLawFits = [coef*(np.arange(1, modeMax, dtype=float)**power) for coef, power in zip(shapeAnalysisObjects[indexLoop].fitParamsPowerLawCoefs, fitPowers)]
newInits = np.array(powerLawFits).transpose()
shapeAnalysisObjects[indexLoop].buildAfterCorrelations(modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, inits = newInits )  #use better initial conditions

shapeObject = shapeAnalysisObjects[indexLoop]
analysisDict = shapeAnalysisObjects[indexLoop].prepareAnalysisDict()

np.save(f'{path}zero{whichZero}_analysis.npy', analysisDict)
print(f"Saved analysis data to {path}. Now making plots.")
"""

dict = np.load(f'{path}zero{whichZero}_analysis.npy', allow_pickle=True).item()
print(f"Loaded analysis data from {path}.")
shapeObject = shapeAnalysis(shapes = None, dt = 1)
shapeObject.buildFromDict(dict)
flockSpeed = params['v0']/shapeObject.meanRadius

# shapeObject.figPower(path, qArray)
# shapeObject.figParams(path, qArray, flockSpeed, zoom = False)
shapeObject.figDispersion(path, qArray, particularQs = [5])
shapeObject.figAutoCorrelations(path, qArray, particularQs = [5])
# plotSimAutoCorrelations(path, analysisDict)
# makeDispersionPlot(path, analysisDict)
# figParams(path, analysisDict, zoom = False)
# figParams(path, analysisDict, zoom = True)
print(f"Done making plots for {path}")