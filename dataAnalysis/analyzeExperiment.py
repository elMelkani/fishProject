#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import numpy as np
from shapely.geometry import Polygon
import pandas as pd
import matplotlib.pyplot as plt
# import shutil # for delet

import sys
sys.path.append("/Volumes/Home Bartololab3/fishProject")

import init_phycalc
from simulations.analysisClass import shapeAnalysis
from fishTools.fileManagement import SHARED_PATH, createFolder
from fishTools.handler import VideoHandler
from fishTools.fitting import processParameters

plt.rcParams['savefig.dpi'] = 300  #500 is nice
plt.rcParams['savefig.format'] = 'jpeg' #jpeg is much faster, png is less compressed

def figureSaver(fig, axes, name):
    fig.savefig(name)
    plt.close(fig)

def getModeMax(radius, gsd):
    physicalRadius = radius * gsd
    qMax = 2 * np.pi / 0.5 # fish of 50 cm
    nMax = qMax * physicalRadius
    return int(nMax)

def deleteAnalysisFolder(eventX):
    print(eventX.path_to_save)
    folder = str(eventX.path_to_save) + "/"
    whereToSave = os.path.join(folder, "dataAnalysisBackground/")
    print(f"Deleting: {whereToSave}")
    for root, dirs, files in os.walk(whereToSave, topdown=False):
        for file in files:
            file_path = os.path.join(root, file)
            try:
                os.remove(file_path)
                print(f"Deleted file: {file_path}")
            except Exception as e:
                print(f"Skipped file {file_path} due to error: {e}")
        for dir in dirs:
            dir_path = os.path.join(root, dir)
            try:
                os.rmdir(dir_path)  # Only deletes if empty
                print(f"Deleted empty folder: {dir_path}")
            except Exception as e:
                print(f"Skipped folder {dir_path} due to error: {e}")

    try:
        os.rmdir(whereToSave)  # Try to remove the top-level folder
        print(f"Deleted analysis folder: {whereToSave}")
    except Exception as e:
        print(f"Skipped analysis folder {whereToSave} due to error: {e}")
    # shutil.rmtree(whereToSave)

def getShapeObject(eventX, gsd, isClockwise):
    print(eventX.path_to_save)
    folder = str(eventX.path_to_save) + "/"
    try:
        contourPoints = np.load(f'{folder}{whichContour}.npy', allow_pickle=True) #shape is (nFrames, nPoints, 2)
        whereToSave = os.path.join(folder, f"anal_{whichContour}/")
        # if whichContour == 'raw':
        #     contourPoints = np.load(f'{folder}raw_contours_for_raw.npy', allow_pickle=True) #shape is (nFrames, nPoints, 2)
        #     whereToSave = os.path.join(folder, "dataAnalysisRaw/")
        # elif whichContour == 'backgrounded':
        #     contourPoints = np.load(f'{folder}raw_contours_for_backgrounded.npy', allow_pickle=True) #shape is (nFrames, nPoints, 2)
        #     whereToSave = os.path.join(folder, "dataAnalysisBackground/")
        # elif whichContour == 'Contours_for_hamptons':
        #     contourPoints = np.load(f'{folder}Contours_for_hamptons.npy', allow_pickle=True) #shape is (nFrames, nPoints, 2)
        #     whereToSave = os.path.join(folder, "../extra/")
    except FileNotFoundError:
        print("No contours found")
        return None, None
    createFolder(whereToSave)
    # contourPoints = contourPoints[:, ::-1, :] #reverse the order of points to make it counter-clockwise
    shapes = []
    for contour in contourPoints:
        shapes.append(Polygon(contour))
    shapeObject = shapeAnalysis(shapes = np.array(shapes), correlationData = None, analysisDictionary = None, dt = 1.0/60)
    shapeObject.GSD = gsd # gsd = 0.01m per pixel
    shapeObject.isClockwise = isClockwise # True means clockwise, False means counter-clockwise
    shapeObject.characteristicString = f" [$\\langle r_0 \\rangle = {shapeObject.meanRadius * shapeObject.GSD:.2f}$ m, $T = {int(shapeObject.tSequence[-1])}$ s]"
    shapeObject.flockSpeed = 0.25# 0.25 m/s
    return shapeObject, whereToSave

def doAllAnalysis(shapeObject, whereToSave):
    if shapeObject is None:
        print("No shape object")
        return 0
    modeMin, modeMax = 2, getModeMax(shapeObject.meanRadius, shapeObject.GSD) + 5
    shapeObject.computeCorrelations(modeMax)

    # shapeObject.figRawShapes(whereToSave)
    figureSaver(*shapeObject.figPower(), rf'{whereToSave}power')
    figureSaver(*shapeObject.figMorphology(), f'{whereToSave}morphology') 
    figureSaver(*shapeObject.figDispersion(normalizeBy = 'area'), f'{whereToSave}dispersion_area') 
    figureSaver(*shapeObject.figDispersion(normalizeBy = 'max'), f'{whereToSave}dispersion_max') 
    figureSaver(*shapeObject.figDispersion(normalizeBy = 'max', type = 'welch'), f'{whereToSave}dispersion_welch_max') 
    figureSaver(*shapeObject.figDispersion(normalizeBy = 'area', type = 'welch'), f'{whereToSave}dispersion_welch_area') 

    ppQs = np.arange(2, modeMax, 1) #in intervals of 10
    types = [{'typeName': 'naive', 'fractionToTake':0.5}, {'typeName': 'normalizedWelch', 'nSegments': 8}, {'typeName': 'welch', 'nSegments': 8}]
    shapeObject.figDispersionSlices(whereToSave, normalizeBy = 'max', particularQs = ppQs, additionalTypes = types)
    figureSaver(*shapeObject.figDispersionParams(), f'{whereToSave}dispersion_fits') 

    np.save(f'{whereToSave}analysis.npy', shapeObject.prepareAnalysisDict())
    print(f"Saved analysis data to {whereToSave}.")
    return 1
    
def doFit(shapeObject, whereToSave, mode = 'doubleExp'):
    whereToSave = os.path.join(whereToSave, f"{mode}/")
    createFolder(whereToSave)
    if mode == 'doubleExp':
        whichZero = 6
        fitModeMin, fitModeMax = 10, shapeObject.modeMax
        fitPowers = [-4, -4, -4, 1, 2, 1, 2] # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
    elif mode == 'normalizedDoubleExp':
        whichZero = 4
        fitModeMin, fitModeMax = 10, shapeObject.modeMax - 10
        fitPowers = [None]*6 # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
    elif mode == 'singleExp':
        whichZero = 4
        fitModeMin, fitModeMax = 5, 30
        fitPowers = [None, None, None] # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
    elif mode == 'normalizedSingleExp':
        whichZero = 4
        fitModeMin, fitModeMax = 5, 30
        fitPowers = [None, None] # guess for powers for the power law of each fitting parameter; None means best one will be chosen.

    shapeObject.analyzeCorrelations(whichZero, fitModeMin, fitModeMax, fitPowers, inits=None, mode = mode)
    powerLawFits = [coef*(np.arange(2, shapeObject.modeMax, dtype=float)**power) for coef, power in zip(shapeObject.fitParamsPowerLawCoefs, shapeObject.fitParamsPowers)]
    newInits = np.array(powerLawFits).transpose()
    shapeObject.analyzeCorrelations(whichZero, fitModeMin, fitModeMax, fitPowers, inits = newInits, mode = mode)  #use better initial conditions

    shapeObject.complexExpFitParams = processParameters(shapeObject.complexExpFitParams, "byOmega", mode).copy()
    figureSaver(*shapeObject.figParams(mode), rf'{whereToSave}params')
    shapeObject.figAutoCorrelations(whereToSave, particularQs = [])

    figureSaver(*shapeObject.zeroTest(mode), rf'{whereToSave}zeroTest')

    np.save(f'{whereToSave}fit.npy', shapeObject.prepareFitDict())
    print(f"Saved fit data to {whereToSave}.")

particular = {'Year': 2024, 'Month': "March", 'Day': 1, 'Number': 00, 'Version': 0}
doForAll = True # Set to False to only do the particular one
mode = 'normalizedSingleExp' #Options: 'doubleExp', 'normalizedDoubleExp', 'singleExp', 'normalizedSingleExp'
whichContour = 'raw_contours' # Options: 'raw', 'backgrounded', 'raw_contours'
whichCSV = 'vortices' # Options: 'topological', 'vortices'

df = pd.read_csv(os.path.join(SHARED_PATH, f"Maxime/csv_files/{whichCSV}.csv"), sep=';')
for ind, row in df.iterrows():
    if not doForAll:
        if not (row['Year'] == particular['Year'] and row['Month'] == particular['Month'] and row['Day'] == particular['Day'] and row['Number'] == particular['Number'] and row['Version'] == particular['Version']):
            continue
    print(f"Working on row {ind}: {row['Day']} {row['Month']} {row['Year']} and video {row['Number']} version {row['Version']}")
    if not row['Contours'] == 1: 
        print(f"No contours, we got {row['Contours']}")
        continue
    eventX = VideoHandler(year = row['Year'], month = row['Month'], day = row['Day'], number = row['Number'], version = row['Version'], N = 10)
    # eventX = VideoHandler(year = particular['Year'], month = particular['Month'], day = particular['Day'], number = particular['Number'], version = particular['Version'], N = 10)
    gsd = row['GSD'] # gsd = 0.01m per pixel
    rotationIndicator = row['CounterClockwise']
    isClockwise = not(rotationIndicator == 1) # 1 means counter-clockwise, 0 means clockwise
    # deleteAnalysisFolder(eventX)
    # print(eventX)
    shapeObject, whereToSave = getShapeObject(eventX, gsd, isClockwise)
    done = doAllAnalysis(shapeObject, whereToSave)
    if done == 1:
        doFit(shapeObject, whereToSave, mode)
        pass

    # if ind > 5:
    #     break
    # break