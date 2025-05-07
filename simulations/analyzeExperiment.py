#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import pickle
import numpy as np
from shapely.geometry import Polygon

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
    contourPoints = np.load(f'{folder}smooth_contours.npy', allow_pickle=True) #shape is (nFrames, nPoints, 2)
    shapes = []
    for contour in contourPoints:
        shapes.append(Polygon(contour))
    shapeObject = shapeAnalysis(shapes = np.array(shapes), correlationData = None, analysisDictionary = None, dt = 1.0/60)
    shapeObject.GSD = 0.01 # gsd = 0.01m per pixel
    return shapeObject, whereToSave
    

eventX = VideoHandler(year = 2022, month = "March", day = 4, number = 19, version = 0, N = 10)
shapeObject, whereToSave = getShapeObject(eventX)
modeMin, modeMax = 2, getModeMax(shapeObject.meanRadius, shapeObject.GSD) + 5
qArray = np.arange(modeMin, modeMax, dtype=float)
whichZero = 6
fitModeMin, fitModeMax = 10, modeMax
fitPowers = [-4, -4, -4, 1, 2, 1, 2] # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
flockSpeed = 0.25*shapeObject.GSD # 0.25 m/s converted back to pixels

shapeObject.computeCorrelations(modeMax)
shapeObject.analyzeCorrelations(modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, inits=None)

shapeObject.prepareForPlot()
# Plots which don't require fitting:
shapeObject.figPower(whereToSave, qArray)

ppQs = np.arange(2, 30 + 1, 1) #in intervals of 10
shapeObject.figDispersion(whereToSave, qArray, particularQs = [])

powerLawFits = [coef*(np.arange(1, modeMax, dtype=float)**power) for coef, power in zip(shapeObject.fitParamsPowerLawCoefs, shapeObject.fitParamsPowers)]
newInits = np.array(powerLawFits).transpose()
shapeObject.analyzeCorrelations(modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, inits = newInits )  #use better initial conditions

shapeObject.figParams(whereToSave, qArray, flockSpeed, zoom = False)
shapeObject.figParams(whereToSave, qArray, flockSpeed, zoom = True)
shapeObject.figAutoCorrelations(whereToSave, qArray, particularQs = [])