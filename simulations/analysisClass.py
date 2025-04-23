#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
from scipy import fft, signal

import init_phycalc
from fishTools.correlation import timeCorrelation
from fishTools.fit import getFit, processParameters, fitPowerLaw
# from tqdm import tqdm

def cartesian2polar(contour):
        return np.linalg.norm(contour,axis=1), np.arctan2(contour[:,1], contour[:,0])

class shapeAnalysis:
    def __init__(self, shapes = None, dt = 1):
        self.shapes = shapes
        if shapes is not None:
            self.iterations = len(shapes)
        else:
            self.iterations = 0
        self.tSequence = np.linspace(0, self.iterations*dt, self.iterations, endpoint=False) #array of time points
        
        self.hQs = None # height deviations as a function of q and t
        self.tSequence = None # array of time points
        self.meanRadius = None # mean radius of flock
        self.correlations = None # correlations of the height deviations
        self.correlationDeviations = None # standard deviation of the correlations
        self.complexExpFitParams = None # fit parameters of the complex exponential sum fitting the correlations
        self.errorsFit = None # errors of the fit
        self.fittedTimes = None # max time considered for creating the fit
        self.fittingFunctions = None # created from tSequence and the fit parameters
        self.fitParamsPowerLawCoefs = None # coefficients of the power law fits on the parameters of the fitting functions
        self.fitParamsPowers = None # corresponding powers of the power law fits

    def prepareAnalysisDict(self):
        analysis = {
            "hQs": self.hQs,
            "tSequence": self.tSequence,
            "meanRadius": self.meanRadius,
            "correlations": self.correlations,
            "correlationDeviations": self.correlationDeviations,
            "complexExpFit": self.complexExpFitParams,
            "errorsFit": self.errorsFit,
            "fittedTimes": self.fittedTimes,
            "fittingFunctions": self.fittingFunctions,
            "fitParamsPowerLawCoefs": self.fitParamsPowerLawCoefs,
            "fitParamsPowers": self.fitParamsPowers
        }
        return analysis
    
    def computeShapeDeviations(self, signalProcess = False, maxIterations = None):
        if self.shapes is None:
            raise ValueError("Shapes not yet defined")
        
        iterations = maxIterations if maxIterations is not None else self.iterations

        interpolationPoints = 1000
        if signalProcess: #filter out the signal
            b, a = signal.butter(1, 1., fs = 60., btype='low', analog=False)
            rDynamic = np.empty((iterations, 1000))
        angleArray = np.linspace(0, 2*np.pi, interpolationPoints, endpoint=False)
        rRawDynamic = np.empty((iterations, 1000))
        for i in range(iterations):
            if self.shapes[i].geom_type == 'MultiPolygon': #multiple polygons detected, normally type is 'Polygon'
                print(f"Contour breaks into several polygons at iteration {i}")
                largest = max(self.shapes[i].geoms, key=lambda p: p.area)
                print(f"We take shape with largest area: {largest.area} while other areas are:")
                for polyIndex, polygon in enumerate(self.shapes[i].geoms):
                    if polygon == largest:
                        continue
                    else:
                        print(f"Shape {polyIndex} has area {polygon.area}")
                shape_x, shape_y = largest.exterior.coords.xy
                #rRawDynamic = rRawDynamic[:i] # keep until fail, remove ith one
                #break
            else:
                shape_x, shape_y = self.shapes[i].exterior.coords.xy
            contour = np.column_stack((shape_x, shape_y))
            center = self.shapes[i].centroid
            rs, thetas = cartesian2polar(contour - center.coords)
            rRawDynamic[i] =  np.interp(angleArray, thetas, rs, period=2*np.pi) #interpolate r(theta) to a array of angles of #interpolationPoints values
            if signalProcess:
                rDynamic[i] = signal.filtfilt(b, a, rRawDynamic[i], axis=0) #application of filtre
            #spectres_TF_r[i] = fft.rfft(dynamic_r[i], norm='forward').T #r as a function of q now
        radii = np.mean(rRawDynamic, axis=0)
        meanRadius = np.mean(radii)
        #TODO: Plot radii to see average shape
        print(f"Mean radius overall is {meanRadius:.2f}")
        hQs = fft.rfft(rRawDynamic - radii, norm='forward') # deviations from the mean as a function of q now rather than theta
        hQs[:,1:] *= 2 #To account for negative frequencies which have the same amplitude because we are dealing with real function.

        self.meanRadius = meanRadius
        self.hQs = hQs
        return meanRadius
    
    def computeCorrelations(self, modeMax):
        correlations = []
        for i in range(modeMax):
            corr = timeCorrelation(self.hQs[:,i])
            correlations.append(corr)
        self.correlations = np.array(correlations)
        self.correlationDeviations = np.zeros((modeMax, self.iterations)) #zero standard deviation since single run
        return self.correlations
    
    def fitTimeCorrelations(self, whichZero, modeMax, inits=None):
        complexExpFit = np.zeros((modeMax, 7)) #for each mode
        errorsFit = np.zeros((modeMax,1))
        fittedTimes = np.zeros(modeMax)
        fitters = []
        for i in range(modeMax):
            corr = self.correlations[i]
            if inits is None or i ==0: #we dont take inits for zero mode anyway
                initParams = np.array([corr[0].real, corr[0].real, 0, 1, 1, -1, 1])
            else:
                initParams = inits[i-1]
            (complexExpFit[i], errorsFit[i], fittedTimes[i], fitter, eqn) = getFit(self.tSequence, corr, whichZero, 6000, initParams)
            fitters.append(fitter)

        self.complexExpFitParams = processParameters(complexExpFit, "byOmega").copy() #reorder the parameters
        self.errorsFit = errorsFit
        self.fittedTimes = fittedTimes
        self.fittingFunctions = fitters
        return 1
    
    def fitParams(self, fitModeMin, fitModeMax, fitPowers):
        qFitArray = np.arange(fitModeMin, fitModeMax, dtype=float)
        fittingCoefs = np.zeros(7)
        for i in range(7):
            fittingCoefs[i] = fitPowerLaw(qFitArray, self.complexExpFitParams[fitModeMin:fitModeMax,i], fitPowers[i])
        self.fitParamsPowerLawCoefs = fittingCoefs
        self.fitParamsPowers = fitPowers
        return fittingCoefs
    
    def buildFromshapes(self, modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, dt = 1, inits=None): 
        #does all the analysis given the shapes
        self.tSequence = np.linspace(0, self.iterations*dt, self.iterations, endpoint=False)
        self.computeShapeDeviations()
        self.computeCorrelations(modeMax)
        self.fitTimeCorrelations(whichZero, modeMax, inits)
        self.fitParams(fitModeMin, fitModeMax, fitPowers)
        return 1
    
    def buildFromCorrelations(self, correlations, correlationDeviations, modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, dt = 1, inits=None): 
        #does all the analysis given the correlations
        self.iterations = correlations.shape[1]
        self.tSequence = np.linspace(0, self.iterations*dt, self.iterations, endpoint=False)
        self.correlations = correlations
        self.correlationDeviations = correlationDeviations
        self.fitTimeCorrelations(whichZero, modeMax, inits)
        self.fitParams(fitModeMin, fitModeMax, fitPowers)
        return 1
    
    def buildAfterCorrelations(self, modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, dt = 1, inits=None): 
        #does all the analysis after the correlations
        self.tSequence = np.linspace(0, self.iterations*dt, self.iterations, endpoint=False)
        self.fitTimeCorrelations(whichZero, modeMax, inits)
        self.fitParams(fitModeMin, fitModeMax, fitPowers)
        return 1
