#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import pickle
from multiprocessing import Pool
import numpy as np

from tqdm import tqdm
import csv

from analysisClass import shapeAnalysis

import init_phycalc
from fishTools.fileManagement import createFolder, REPO_PATH, loadDictFromCSV

pickle.DEFAULT_PROTOCOL = pickle.HIGHEST_PROTOCOL

N, iterations = 20000, 15000
nRealizations = 1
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
fileName = ""

loadParams = False
if loadParams:
    params = loadDictFromCSV(f"{folder}{fileName}params.csv")

startClip, endClip = 100, 200 # clip the first 100 iterations and the last 200 iterations
skipTheseSeeds = []
shapeAnalysisObjects = []
for seed in range(nRealizations):
    shapes = []
    with open(f"{folder}run{seed}/{fileName}{seed}.pkl", "rb") as f:
        try:
            while True:
                # Load each object until EOFError is raised
                _, _, shape = pickle.load(f)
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
    shapeAnalysisObjects.append(shapeAnalysis(shapes = shapes, dt = 1)) #the iterations will be deduced from the shape data
    print(f"Done reading file {seed}")

radii = [analysisObject.meanRadius for analysisObject in shapeAnalysisObjects]
meanRadiusOverall = np.mean(radii)
flockSpeed = params['v0']/meanRadiusOverall
print(f"With mean radius of {meanRadiusOverall:.2f}, we can calculate up to {int(2*np.pi*meanRadiusOverall)} modes")


modeMin, modeMax = 2, 150
qArray = np.arange(modeMin, modeMax, dtype=float)
whichZero = 6
fitModeMin, fitModeMax = 8, 130
fitPowers = [-4, -2, 0, 1, 2, 1, 2] #guesses for the powers for the power law of each fitting parameter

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

shapeObject = shapeAnalysis(shapes = None, correlationData = None, analysisDictionary = dict, dt = 1)
flockSpeed = params['v0']/shapeObject.meanRadius

shapeObject.analyzeCorrelations(modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, inits = None ) 

print(f"New power law coefs are: {shapeObject.fitParamsPowerLawCoefs}")
print(f"New powers are: {shapeObject.fitParamsPowers}")
powerLawFits = [coef*(np.arange(1, modeMax, dtype=float)**power) for coef, power in zip(shapeObject.fitParamsPowerLawCoefs, shapeObject.fitParamsPowers)]
newInits = np.array(powerLawFits).transpose()
shapeObject.analyzeCorrelations(modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, inits = None )  #use better initial conditions
print(f"New power law coefs are: {shapeObject.fitParamsPowerLawCoefs}")
print(f"New powers are: {shapeObject.fitParamsPowers}")

shapeObject.figPower(path, qArray)
shapeObject.figParams(path, qArray, flockSpeed, zoom = False)
shapeObject.figParams(path, qArray, flockSpeed, zoom = True)
# shapeObject.figDispersion(path, qArray, particularQs = np.arange(2, fitModeMax, 3))
shapeObject.figAutoCorrelations(path, qArray, particularQs = [])
print(f"Done making plots for {path}")