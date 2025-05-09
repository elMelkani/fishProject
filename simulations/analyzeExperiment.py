#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import numpy as np
from shapely.geometry import Polygon
import pandas as pd

from analysisClass import shapeAnalysis

import init_phycalc
from fishTools.fileManagement import REPO_PATH, SHARED_PATH, createFolder
from fishTools.handler import VideoHandler

def getModeMax(radius, gsd):
    physicalRadius = radius * gsd
    qMax = 2 * np.pi / 0.5 # fish of 50 cm
    nMax = qMax * physicalRadius
    return int(nMax)

def getShapeObject(eventX):
    print(eventX.path_to_save)
    folder = str(eventX.path_to_save) + "/"
    whereToSave = os.path.join(folder, "dataAnalysis/")
    createFolder(whereToSave)
    try:
        contourPoints = np.load(f'{folder}smooth_contours.npy', allow_pickle=True) #shape is (nFrames, nPoints, 2)
    except FileNotFoundError:
        print("No contours found")
        return None, None
    # contourPoints = contourPoints[:, ::-1, :] #reverse the order of points to make it counter-clockwise
    shapes = []
    for contour in contourPoints:
        shapes.append(Polygon(contour))
    shapeObject = shapeAnalysis(shapes = np.array(shapes), correlationData = None, analysisDictionary = None, dt = 1.0/60)
    shapeObject.GSD = 0.01 # gsd = 0.01m per pixel
    return shapeObject, whereToSave

def doAllAnalysis(eventX):
    shapeObject, whereToSave = getShapeObject(eventX)
    if shapeObject is None:
        print("No shape object")
        return
    modeMin, modeMax = 2, getModeMax(shapeObject.meanRadius, shapeObject.GSD) + 5
    qArray = np.arange(modeMin, modeMax, dtype=float)
    fitModeMin, fitModeMax = 10, modeMax
    fitPowers = [-4, -4, -4, 1, 2, 1, 2] # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
    flockSpeed = 0.25*shapeObject.GSD # 0.25 m/s converted back to pixels

    shapeObject.computeCorrelations(modeMax)
    shapeObject.analyzeCorrelations(modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, inits=None)
    shapeObject.prepareForPlot()

    # Plots which don't require fitting:
    shapeObject.meanShapeAnalysis(whereToSave)
    shapeObject.figPower(whereToSave, qArray)
    ppQs = np.arange(2, 30 + 1, 1) #in intervals of 10
    shapeObject.figDispersion(whereToSave, qArray, particularQs = [])

    powerLawFits = [coef*(np.arange(1, modeMax, dtype=float)**power) for coef, power in zip(shapeObject.fitParamsPowerLawCoefs, shapeObject.fitParamsPowers)]
    newInits = np.array(powerLawFits).transpose()
    shapeObject.analyzeCorrelations(modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, inits = newInits )  #use better initial conditions

    shapeObject.figParams(whereToSave, qArray, flockSpeed, zoom = False)
    shapeObject.figParams(whereToSave, qArray, flockSpeed, zoom = True)
    shapeObject.figAutoCorrelations(whereToSave, qArray, particularQs = [])

whichZero = 6
doForAll = False
if doForAll:
    df = pd.read_csv(os.path.join(SHARED_PATH, "Maxime/csv_files/vortices_last.csv"), sep=';')
    for _, row in df.iterrows():
        print(f"Working on {row['Day']} {row['Month']} {row['Year']} and video {row['Number']} version {row['Version']}")
        if not row['Contours'] == "1": 
            print("No contours")
            continue
        eventX = VideoHandler(year = row['Year'], month = row['Month'], day = row['Day'], number = row['Number'], version = row['Version'], N = 10)
        doAllAnalysis(eventX)
else:
    eventX = VideoHandler(year = 2022, month = "March", day = 4, number = 20, version = 0, N = 10)
    doAllAnalysis(eventX)