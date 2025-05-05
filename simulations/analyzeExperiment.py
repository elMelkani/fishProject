#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import pickle
import numpy as np
from shapely.geometry import Polygon

from analysisClass import shapeAnalysis

import init_phycalc
from fishTools.fileManagement import REPO_PATH, SHARED_PATH, createFolder

folder = os.path.join(SHARED_PATH, "Maxime/Corrected/Abaco_March_2022/Day1/DJI_0014_0/")
whereToSave = os.path.join(folder, "dataAnalysis/")
createFolder(whereToSave)
contourPoints = np.load(f'{folder}smooth_contours.npy', allow_pickle=True) #shape is (nFrames, nPoints, 2)

shapes = []
for contour in contourPoints:
    shapes.append(Polygon(contour))
shapes = np.array(shapes)
shapeObject = shapeAnalysis(shapes = shapes, correlationData = None, analysisDictionary = None, dt = 1.0/60)

modeMin, modeMax = 2, 150
qArray = np.arange(modeMin, modeMax, dtype=float)
whichZero = 6
fitModeMin, fitModeMax = 10, 60
fitPowers = [-4, -4, -4, 1, 2, 1, 2] # guess for powers for the power law of each fitting parameter; None means best one will be chosen.

shapeObject.computeCorrelations(modeMax)
shapeObject.analyzeCorrelations(modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, inits=None)

# Plots which don't require fitting:
shapeObject.figPower(whereToSave, qArray)
shapeObject.figDispersion(whereToSave, qArray, particularQs = np.arange(2, 30 + 1, 1)) #in intervals of 10

powerLawFits = [coef*(np.arange(1, modeMax, dtype=float)**power) for coef, power in zip(shapeObject.fitParamsPowerLawCoefs, shapeObject.fitParamsPowers)]
newInits = np.array(powerLawFits).transpose()
shapeObject.analyzeCorrelations(modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, inits = newInits )  #use better initial conditions

flockSpeed = 0.0

shapeObject.figParams(whereToSave, qArray, flockSpeed, zoom = False)
# shapeObject.figDispersion(whereToSave, qArray, particularQs = np.arange(5, modeMax + 1, 10)) #in intervals of 10
# shapeObject.figAutoCorrelations(whereToSave, qArray, particularQs = [])
