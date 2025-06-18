#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import numpy as np
from shapely.geometry import Polygon
import pandas as pd

import init_phycalc
from simulations.analysisClass import shapeAnalysis
from fishTools.fileManagement import SHARED_PATH, createFolder
from fishTools.handler import VideoHandler

def getModeMax(radius, gsd):
    physicalRadius = radius * gsd
    qMax = 2 * np.pi / 0.5 # fish of 50 cm
    nMax = qMax * physicalRadius
    return int(nMax)

def getShapeObject(eventX, gsd, isClockwise):
    print(eventX.path_to_save)
    folder = str(eventX.path_to_save) + "/"
    whereToSave = os.path.join(folder, "dataAnalysisBackground/")
    createFolder(whereToSave)
    try:
        contourPoints = np.load(f'{folder}raw_contours.npy', allow_pickle=True) #shape is (nFrames, nPoints, 2)
    except FileNotFoundError:
        print("No contours found")
        return None, None
    # contourPoints = contourPoints[:, ::-1, :] #reverse the order of points to make it counter-clockwise
    shapes = []
    for contour in contourPoints:
        shapes.append(Polygon(contour))
    shapeObject = shapeAnalysis(shapes = np.array(shapes), correlationData = None, analysisDictionary = None, dt = 1.0/60, plotRawPath = whereToSave)
    shapeObject.GSD = gsd # gsd = 0.01m per pixel
    shapeObject.isClockwise = isClockwise # True means clockwise, False means counter-clockwise
    return shapeObject, whereToSave

def doAllAnalysis(shapeObject, whereToSave):
    if shapeObject is None:
        print("No shape object")
        return
    whichZero = 6
    modeMin, modeMax = 2, getModeMax(shapeObject.meanRadius, shapeObject.GSD) + 5
    qArray = np.arange(modeMin, modeMax, dtype=float)
    fitModeMin, fitModeMax = 10, modeMax
    fitPowers = [-4, -4, -4, 1, 2, 1, 2] # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
    flockSpeed = 0.25# 0.25 m/s

    shapeObject.computeCorrelations(modeMax)
    shapeObject.analyzeCorrelations(modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, inits=None)
    shapeObject.prepareForPlot()

    # Plots which don't require fitting:
    shapeObject.meanShapeAnalysis(whereToSave)
    shapeObject.figPower(whereToSave, qArray)
    ppQs = np.arange(2, 30 + 1, 1) #in intervals of 10
    shapeObject.figDispersion(whereToSave, qArray, normalizeBy = 'area', particularQs = [])
    shapeObject.figDispersion(whereToSave, qArray, normalizeBy = 'max', particularQs = [])

    powerLawFits = [coef*(np.arange(1, modeMax, dtype=float)**power) for coef, power in zip(shapeObject.fitParamsPowerLawCoefs, shapeObject.fitParamsPowers)]
    newInits = np.array(powerLawFits).transpose()
    shapeObject.analyzeCorrelations(modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, inits = newInits )  #use better initial conditions

    shapeObject.figParams(whereToSave, qArray, flockSpeed, zoom = False)
    shapeObject.figParams(whereToSave, qArray, flockSpeed, zoom = True)
    shapeObject.figAutoCorrelations(whereToSave, qArray, particularQs = [])

    analysisDict = shapeObject.prepareAnalysisDict()
    np.save(f'{whereToSave}analysis.npy', analysisDict)
    print(f"Saved analysis data to {whereToSave}.")

def doAllAnalysisSingle(shapeObject, whereToSave):
    if shapeObject is None:
        print("No shape object")
        return
    whichZero = 4

    whereToSaveSingle = os.path.join(whereToSave, "singleExp/")
    createFolder(whereToSaveSingle)
    
    modeMin, modeMax = 2, getModeMax(shapeObject.meanRadius, shapeObject.GSD) + 5
    qArray = np.arange(modeMin, modeMax, dtype=float)
    flockSpeed = 0.25# 0.25 m/s

    shapeObject.computeCorrelations(modeMax)
    shapeObject.fitTimeCorrelations(whichZero, modeMax, inits=None, mode = 'singleExp')
    shapeObject.prepareForPlot()

    fitModeMin, fitModeMax = 5, 30
    fitPowers = [None, None, None] # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
    shapeObject.fitParamsSingle(fitModeMin, fitModeMax, fitPowers)

    powerLawFits = [coef*(np.arange(1, modeMax, dtype=float)**power) for coef, power in zip(shapeObject.fitParamsPowerLawCoefs, shapeObject.fitParamsPowers)]
    newInits = np.array(powerLawFits).transpose()
    shapeObject.fitTimeCorrelations(whichZero, modeMax, inits=newInits, mode = 'singleExp')

    shapeObject.figParamsSingle(whereToSaveSingle, qArray, flockSpeed)
    shapeObject.figAutoCorrelations(whereToSaveSingle, qArray, particularQs = [])

    analysisDict = shapeObject.prepareAnalysisDict()
    np.save(f'{whereToSaveSingle}analysis.npy', analysisDict)
    print(f"Saved analysis data to {whereToSaveSingle}.")

particular ={'Year': 2022, 'Month': "March", 'Day': 1, 'Number': 12, 'Version': 0}
doForAll = True # Set to False to only do the particular one

# df = pd.read_csv(os.path.join(SHARED_PATH, "Maxime/csv_files/topological.csv"), sep=';')
df = pd.read_csv(os.path.join(SHARED_PATH, "Maxime/csv_files/vortices.csv"), sep=';')
for ind, row in df.iterrows():
    if not doForAll:
        if not (row['Year'] == particular['Year'] and row['Month'] == particular['Month'] and row['Day'] == particular['Day'] and row['Number'] == particular['Number'] and row['Version'] == particular['Version']):
            continue
    print(f"Working on row {ind}: {row['Day']} {row['Month']} {row['Year']} and video {row['Number']} version {row['Version']}")
    if not row['Contours'] == 1: 
        print(f"No contours, we got {row['Contours']}")
        continue
    eventX = VideoHandler(year = row['Year'], month = row['Month'], day = row['Day'], number = row['Number'], version = row['Version'], N = 10)
    gsd = row['GSD'] # gsd = 0.01m per pixel
    # gsd = 0.01 # Default GSD, can be changed later if needed
    rotationIndicator = row['CounterClockwise']
    isClockwise = not(rotationIndicator == 1) # 1 means counter-clockwise, 0 means clockwise
    shapeObject, whereToSave = getShapeObject(eventX, gsd, isClockwise)
    doAllAnalysis(shapeObject, whereToSave)