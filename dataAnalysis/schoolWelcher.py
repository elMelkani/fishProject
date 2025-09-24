import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.append('/Volumes/Home Bartololab3/fishProject')

from fishTools.fileManagement import SHARED_PATH, createFolder, figureSaver
from fishTools.fitting import fitPowerLaw, getFittingFunction, processParameters
from fishTools.correlation import normalizedDispersionWelch, dispersionWelchSegments, timeCorrelationWelchSegments, timeCorrelationWelch, getSegmentsForWelchFromManySignals
from dataAnalysis.experimentsTools import getCategoryString, getDictofInfos, getAllCategories, getLabelStrings
from simulations.analysisClassWelch import shapeAnalysis

df = pd.read_csv(os.path.join(SHARED_PATH, "Abhijeet/csv_files/vorticesAbhijeetToUse.csv"), sep=';')
whichContour = 'raw_contours' # Options: 'raw', 'backgrounded'
mode = 'normalizedSingleExp' #Options: 'doubleExp', 'normalizedDoubleExp', 'singleExp', 'normalizedSingleExp'
_, combinationsSchoolWise = getAllCategories()

def getInformation(categoryDict: dict, list1: list[str], list2: list[str]) -> tuple[dict, dict, bool]:
    success = True
    dictAnalysisPath = f"anal_{whichContour}/analysis.npy"
    dictFitPath = f"anal_{whichContour}/{mode}/fit.npy"
    infoDict = getDictofInfos(df, categoryDict, list1, dictAnalysisPath)
    if len(list2) != 0:
        fitDict = getDictofInfos(df, categoryDict, list2, dictFitPath)
        if not infoDict['rowIndices'] == fitDict['rowIndices']:
            print(f"Mismatch between the two dicts, we have {infoDict['rowIndices']} and {fitDict['rowIndices']}")
            success = False
    else:
        fitDict = {}
    
    if len(infoDict['rowIndices']) == 0:
        print(f"No data found for category {getCategoryString(categoryDict)}")
        success = False

    return infoDict, fitDict, success

categoryDict = {
    'School_ID': 4
}

boolPower = False
boolFit = True
boolShapes = False

periodMultiple = 8 # how many periods to use for the segment length in welch

if mode == 'normalizedDoubleExp':
    whichZero = 6
    fitModeMin, fitModeMax = 4, 55
    fitPowers = [None]*6 # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
elif mode == 'normalizedSingleExp':
    whichZero = 4
    fitModeMin, fitModeMax = 4, 55
    fitPowers = [None, None] # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
    

categories = [categoryDict]
for categoryDict in combinationsSchoolWise: # use combinationsDateWise or combinationsSchoolWise or categories
    catString = getCategoryString(categoryDict)
    print(f"At category {catString}")
    whereToSave = os.path.join(SHARED_PATH, f"Abhijeet/dataLab/{catString}/")
    createFolder(whereToSave)

    infoDict, _, success = getInformation(categoryDict, ['hQs', 'meanRadius'], [])
    if not success:
        continue

    modeMax = 75
    qArray = np.arange(2, modeMax, dtype=float)

    meanCorrelationPerQ = []
    deviationPerQ = []

    speed = 0.2 # m/s

    gsds = np.array(infoDict['gsds'])
    radiiInMeters = gsds * np.array(infoDict['meanRadius'])
    meanRadius = np.mean(radiiInMeters)

    for q in range(modeMax):
        if q == 0:
            periodEstimate = 1000 # arbitrary
        else:
            periodEstimateInSeconds = 2*np.pi*meanRadius/ (q*speed) # omega is v0 * qPhys and qPhys is q by radius
            periodEstimate = 60*periodEstimateInSeconds # in frames, assuming 60 fps
        allSignals = []
        for j, hqs in enumerate(infoDict['hQs']):
            signal = infoDict['gsds'][j] * hqs.T[q] # Scale by gsd to get meters
            allSignals.append(signal.conj())
        allSegs = getSegmentsForWelchFromManySignals(allSignals, nperseg = int(periodMultiple*periodEstimate), overlapFraction = 0.5, window='hann')

        corr, dev = timeCorrelationWelchSegments(allSegs)
        meanCorrelationPerQ.append(corr)
        deviationPerQ.append(dev)

    shapeObject = shapeAnalysis(correlationData = (meanCorrelationPerQ, deviationPerQ), dt = 1.0/60) #the effective iterations will be deduced from the shape data
    shapeObject.meanRadius = meanRadius #the only information from real space
    shapeObject.flockSpeed = speed
    shapeObject.characteristicString = f' School_ID {categoryDict["School_ID"]}'
    shapeObject.GSD = 1 # dummy value since we already have meanRadius in meters

    shapeObject.analyzeCorrelations(whichZero, fitModeMin, fitModeMax, fitPowers, inits = None, mode = mode) 
    powerLawFits = [coef*(np.arange(2, shapeObject.modeMax, dtype=float)**power) for coef, power in zip(shapeObject.fitParamsPowerLawCoefs, shapeObject.fitParamsPowers)]
    newInits = np.array(powerLawFits).transpose()
    shapeObject.analyzeCorrelations(whichZero, fitModeMin, fitModeMax, fitPowers, inits = newInits, mode = mode) #use better initial conditions

    shapeObject.complexExpFitParams = processParameters(shapeObject.complexExpFitParams, "byOmega", mode).copy()
    figureSaver(*shapeObject.figParams(mode), rf'{whereToSave}params.png')
    shapeObject.figAutoCorrelations(whereToSave, particularQs = [])

    # figureSaver(*shapeObject.zeroTest(mode), rf'{whereToSave}zeroTest')

    np.save(f'{whereToSave}fit.npy', shapeObject.prepareFitDict())
    print(f"Saved fit data to {whereToSave}.")

