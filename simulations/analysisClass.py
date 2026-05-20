#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
from scipy import fft, signal
# import plotly.graph_objects as go
from shapely.geometry import Point
# from tqdm import tqdm

import init_phycalc
from fishTools.correlation import timeCorrelation, dispersionCalculation, normalizedDispersionWelch, dispersionCalculationWelch
from fishTools.fitting import getFittingFunction, getFit, getNParams, processParameters, fitPowerLaw, fitPowerLawLinear, fitDispersion, normalizedLorentzianGeneral, eqnNormalizedLorentzianGeneral, normalizedLorentzian, eqnNormalizedLorentzian
from fishTools.plotting import plotAutocorrelation, plotAutocorrelations, plotDispersion, plotDispersionSlice, giveSecondAxis, getParameterNames, plotParams2
from simulations.fishSimulateFunctions import shapePercentageOrderParameter, polygonCentroid

plt.rcParams['savefig.dpi'] = 300  #500 is nice
plt.rcParams['savefig.format'] = 'jpeg' #jpeg is much faster, png is less compressed
plt.ioff() #turn off interactive mode
figSize = (9, 5.5)
figSize2 = (10.5, 6.0) #for plots with 3 columns
figSizeThreePanel = (18,6) # for plots with 3 columns

def cartesian2polar(contour, checkClockwise = False):
    # turns out correcting the order is not important. So we keep checkClockwise as False.
    rs, thetas =  np.linalg.norm(contour,axis=1), np.arctan2(contour[:,1], contour[:,0])
    if checkClockwise:
        dtheta = (thetas[1]- thetas[0])% (2*np.pi) #if thetas[1] is slightly more anticlockwise than thetas[0] this is a small number. otherwise it is near 2pi
        print(f"Theta big is {thetas[1]} and theta small is {thetas[0]}")
        if dtheta > np.pi: # going clockwise
            print("Contour points are not in counterclockwise order, correcting them.")
            cartesian2polar(contour[::-1], checkClockwise) #reverse the points and send back
    return rs, thetas

class shapeAnalysis:
    # There are three mutually exclusive ways to create the object. Shapes, correlations, or dictionary of analysis. The other two should be None.
    def __init__(self, shapes = None, correlationData = None, analysisDictionary = None, dt = 1):
        
        self.dt = dt # time step: 1 for simulation, 1/60 for video

        # Initialize everything else to default values
        self.GSD = None # scaling factor in m/pixel
        self.isClockwise = True # True means clockwise, False means counter-clockwise
        self.characteristicString = None # string to be used in plots

        self.shapes = None
        self.iterations = None # length of time sequence
        self.tSequence = None

        self.rRaw = None
        self.meanShape = None
        self.hQs = None # height deviations as a function of q and t
        self.meanRadius = None # mean radius of flock in pixels

        self.correlations = None # correlations of the height deviations
        self.correlationDeviations = None # standard deviation of the correlations
        self.modeMax = None

        self.complexExpFitParams = None # fit parameters of the complex exponential sum fitting the correlations
        self.errorsFit = None # errors of the fit
        self.fittedTimes = None # max time considered for creating the fit
        self.fittingFunctions = None # created from tSequence and the fit parameters
        self.fitParamsPowerLawCoefs = None # coefficients of the power law fits on the parameters of the fitting functions
        self.fitParamsPowers = None # corresponding powers of the power law fits

        self.flockSpeed = None

        if shapes is None and correlationData is None and analysisDictionary is not None: #build from dictionary
            self.GSD = analysisDictionary["GSD"]
            self.isClockwise = analysisDictionary["isClockwise"]
            self.tSequence = analysisDictionary["tSequence"]

            self.shapes = analysisDictionary["shapes"]
            self.meanShape = analysisDictionary["meanShape"]
            self.rRaw = analysisDictionary["rRaw"]
            self.hQs = analysisDictionary["hQs"]
            self.meanRadius = analysisDictionary["meanRadius"]

            self.correlations = analysisDictionary["correlations"]
            self.correlationDeviations = analysisDictionary["correlationDeviations"]

            self.complexExpFitParams = analysisDictionary["complexExpFit"]
            self.errorsFit = analysisDictionary["errorsFit"]
            self.fittedTimes = analysisDictionary["fittedTimes"]
            self.fittingFunctions = analysisDictionary["fittingFunctions"]
            self.fitParamsPowerLawCoefs = analysisDictionary["fitParamsPowerLawCoefs"]
            self.fitParamsPowers = analysisDictionary["fitParamsPowers"]

            self.otherDetails = analysisDictionary.get("otherDetails", None)

            self.iterations = len(self.tSequence)
            self.dt = self.tSequence[1] - self.tSequence[0]
            print(f"Shape analysis object created with {self.iterations} time points.")
        
        if shapes is not None and correlationData is None and analysisDictionary is None: #build from shapes
            self.shapes = shapes
            self.iterations = len(shapes)
            self.tSequence = np.linspace(0, self.iterations*dt, self.iterations, endpoint = False) #array of time points will have same size as iterations
            self.computeShapeDeviations() # will compute mean radius and hQs
            print(f"Shape analysis object created with {self.iterations} time points and fluctuations computed.")

        if shapes is None and correlationData is not None and analysisDictionary is None: #build from shapes
            correlations, correlationDeviations = correlationData
            self.iterations = correlations.shape[1]
            self.tSequence = np.linspace(0, self.iterations*dt, self.iterations, endpoint=False)
            self.correlations = correlations
            self.correlationDeviations = correlationDeviations
            self.modeMax = correlations.shape[0]
            print(f"Shape analysis object created with {self.iterations} time points.")

        self.dispersionFitParams = {} 
        return
    
    def returnType(self):
        if self.dt < 0.2: #dt is 1/60 for experiments
            return 'experiment'
        else: #dt is 1 for simulations
            return 'simulation'
    
    def prepareAnalysisDict(self): #TODO: cut hqs up to modeMax
        analysis = {
            "GSD": self.GSD,
            "isClockwise": self.isClockwise,
            "tSequence": self.tSequence,

            # "shapes": self.shapes,
            "rRaw": self.rRaw,
            "hQs": self.hQs,
            "meanShape": self.meanShape,
            "meanRadius": self.meanRadius,

            "correlations": self.correlations,

            "dispersionFitParams": self.dispersionFitParams
        }
        return analysis
    
    def prepareFitDict(self):
        analysis = {
            "GSD": self.GSD,
            "isClockwise": self.isClockwise,
            "tSequence": self.tSequence,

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
    
    def analyzeCorrelations(self, whichZero, fitModeMin, fitModeMax, fitPowers, inits=None, mode = 'normalizedSingleExp'): 
        #does all the analysis on the computed correlations
        self.fitTimeCorrelations(whichZero, inits, mode)
        self.fitParams(fitModeMin, fitModeMax, fitPowers, mode)
        return 1
   
    # Shape analysis functions
    def computeShapeDeviations(self, signalProcess = False):
        if self.shapes is None:
            raise ValueError("Shapes not yet defined")
        shapes = self.shapes 
        iterations = len(shapes)

        interpolationPoints = 1000
        if signalProcess: #filter out the signal
            b, a = signal.butter(1, 1., fs = 60., btype='low', analog=False)
            rFiltered = np.empty((iterations, 1000))
        angleArray = np.linspace(0, 2*np.pi, interpolationPoints, endpoint = False) #Note that we assume angles are increasing and hence points should be in counterclockwise direction.
        rRaw = np.empty((iterations, interpolationPoints))
        for i in range(iterations):
            if self.shapes[i].geom_type == 'MultiPolygon': #multiple polygons detected, normally type is 'Polygon'
                largest = max(self.shapes[i].geoms, key=lambda p: p.area)
                shapePercentage, _ = shapePercentageOrderParameter(self.shapes[i]) # percentage of area in the largest polygon
                print(f"Contour breaks into several polygons at iteration {i}. We take shape with {shapePercentage:.2f} fractional area.")
                shape_x, shape_y = largest.exterior.coords.xy
            else: #single polygon
                shape_x, shape_y = self.shapes[i].exterior.coords.xy
            contour = np.column_stack((shape_x, shape_y))
            # center = self.shapes[i].centroid
            center = polygonCentroid(contour)
            rs, thetas = cartesian2polar(contour - center.coords)
            rRaw[i] =  np.interp(angleArray, thetas, rs, period=2*np.pi) #interpolate r(theta) to a array of angles of #interpolationPoints values
            if signalProcess:
                rFiltered[i] = signal.filtfilt(b, a, rRaw[i], axis=0)
        meanShape = np.mean(rRaw, axis=0) #this mean is over time. rRaw has shape (iterations, 1000).
        meanRadius = np.mean(meanShape) #this mean is over angles
        print(f"Mean radius is {meanRadius:.2f}")
        hQs = fft.rfft(rRaw - meanShape, norm='forward') # deviations from the mean as a function of q now rather than theta
        hQs[:,1:] *= 2 #To account for negative frequencies which have the same amplitude because we are dealing with real function.

        self.rRaw = rRaw
        self.meanShape = meanShape
        self.meanRadius = meanRadius
        self.hQs = hQs
        return meanRadius

    def computeCorrelations(self, modeMax):
        self.correlations = np.zeros((modeMax, self.iterations), dtype=complex) #correlations of the height deviations as a function of q and t
        for i in range(modeMax):
            if not self.isClockwise: #counterclockwise flock or a simulation
                self.correlations[i] = timeCorrelation(self.hQs[:,i]) #see time correlation defintion to see why we conjugate hQs.
            else:
                self.correlations[i] = timeCorrelation(np.conj(self.hQs[:,i])) #see time correlation defintion to see why we conjugate hQs.
        self.correlationDeviations = np.zeros((modeMax, self.iterations)) #zero standard deviation since single run
        self.modeMax = modeMax
        return self.correlations
    
    def fitTimeCorrelations(self, whichZero, inits=None, mode = 'doubleExp'):
        nParams = getNParams(mode) #get the number of parameters for the fitting function
        complexExpFit = np.zeros((self.modeMax, nParams)) #for each mode
        errorsFit = np.zeros((self.modeMax, 1))
        fittedTimes = np.zeros(self.modeMax)
        fitters = []
        for i in range(self.modeMax):
            if i==0 or i==1: #we will not fit for these.
                complexExpFit[i], errorsFit[i], fittedTimes[i] = np.zeros(nParams), 0, self.iterations - 1
                fitters.append(np.zeros(self.iterations))
                continue
            if mode == 'doubleExp' or mode == 'singleExp':
                corr = self.correlations[i]
            elif mode == 'normalizedDoubleExp' or mode == 'normalizedSingleExp':
                corr = self.correlations[i] / self.correlations[i][0] #normalize the correlation by the first point
            if inits is None: # we guess some initial conditions
                if mode == 'singleExp':
                    initParams = np.array([corr[0].real, 1, 1])
                elif nParams == 7:
                    initParams = np.array([corr[0].real, corr[0].real, 0, 1, 1, -1, 1])
                elif nParams == 6:
                    initParams = np.array([0.5, 0.1, 1, 1, -1, 1])
                elif mode == 'normalizedSingleExp':
                    initParams = np.array([1, 1])
            else:
                initParams = inits[i-2] #conventionally inits provided start from mode 2
            (complexExpFit[i], errorsFit[i], fittedTimes[i], fitter, _) = getFit(self.tSequence, corr, whichZero, initParams = initParams, mode = mode)
            fitters.append(fitter)
        if nParams == 7:
            self.complexExpFitParams = processParameters(complexExpFit, "byOmega").copy() #reorder the parameters
        else:
            self.complexExpFitParams = complexExpFit.copy()
        self.errorsFit = errorsFit
        self.fittedTimes = fittedTimes
        self.fittingFunctions = fitters
        return 1
    
    def fitParams(self, fitModeMin, fitModeMax, fitPowers, mode = 'doubleExp'):
        qFitArray = np.arange(fitModeMin, fitModeMax, dtype=float)
        nParams = getNParams(mode) #get the number of parameters for the fitting function
        fittingCoefs = np.zeros(nParams)
        optimalFitPowers = np.zeros(nParams)
        if mode == 'doubleExp':
            for i in range(nParams):
                if i==4 or i==6: #lambdas: want to ensure positive coef here
                    fittingCoefs[i], optimalFitPowers[i] = fitPowerLaw(qFitArray, self.complexExpFitParams[fitModeMin:fitModeMax,i], fitPowers[i], coefPositive=True)
                if i==3 or i==5: #omegas: want to ensure fixed power = 1 here
                    # fittingCoefs[i], optimalFitPowers[i] = fitPowerLaw(qFitArray, self.complexExpFitParams[fitModeMin:fitModeMax,i], fitPowers[i], fixedPower=True)
                    fittingCoefs[i], optimalFitPowers[i] = fitPowerLaw(qFitArray, self.complexExpFitParams[fitModeMin:fitModeMax,i], fitPowers[i])
                else:
                    fittingCoefs[i], optimalFitPowers[i] = fitPowerLaw(qFitArray, self.complexExpFitParams[fitModeMin:fitModeMax,i], fitPowers[i])
        elif mode == 'normalizedDoubleExp':
            for i in range(6):
                if i == 3 or i == 5: #lambdas: want to ensure positive coef here
                    fittingCoefs[i], optimalFitPowers[i] = fitPowerLaw(qFitArray, self.complexExpFitParams[fitModeMin:fitModeMax,i], fitPowers[i], coefPositive=True)
                if i == 2 or i == 4: #omegas: want to ensure fixed power = 1 here
                    fittingCoefs[i], optimalFitPowers[i] = fitPowerLaw(qFitArray, self.complexExpFitParams[fitModeMin:fitModeMax,i], fitPowers[i])
                else:
                    fittingCoefs[i], optimalFitPowers[i] = fitPowerLaw(qFitArray, self.complexExpFitParams[fitModeMin:fitModeMax,i], fitPowers[i])
        elif mode == 'normalizedSingleExp' or mode == 'singleExp':
            for i in range(nParams):
                if fitPowers[i] is not None:
                    fixedPower = True
                else:
                    fixedPower = False
                fittingCoefs[i], optimalFitPowers[i] = fitPowerLaw(qFitArray, self.complexExpFitParams[fitModeMin:fitModeMax,i], fitPowers[i], fixedPower = fixedPower)
        powStrings = ', '.join(f'{pow:.2f}' for pow in optimalFitPowers)
        print(f"Optimal fitting powers for mode {mode} fit: {powStrings}")
        self.fitParamsPowerLawCoefs = fittingCoefs
        self.fitParamsPowers = optimalFitPowers
        return fittingCoefs

    def giveSecondAxisWrapper(self, ax):
        if self.GSD is not None:
            scalingFactor = 1/(self.meanRadius * self.GSD)
            giveSecondAxis(ax, scalingFactor, xlabel = r"$q = \frac{n}{\langle r_0 \rangle} (m^{-1})$")
            return 1
        else:
            return 0
    
    def plotMeanSpeed(self, ax, qArray):
        if self.flockSpeed is not None:
            if self.returnType() == 'experiment':
                multiplier = self.flockSpeed/(self.meanRadius*self.GSD) #divide by radius in m.
            else:
                multiplier = self.flockSpeed/self.meanRadius # divide by radius in simulation units.
            # multiplier is speed/radius which needs to be multiplied by the mode number.
            ax.plot(qArray, qArray*multiplier, ":", label=f"$\\omega = v_0 q = {self.flockSpeed:.2f}q = {multiplier:.1e}n$", color='magenta') # note that qArray is actually array of mode numbers
            return 1
        return 0
    
    # Shape statistics plotting functions

    def figRawShapes(self, path):
        print('Plotting 3d shapes')
        T = self.rRaw.shape[0] 
        interpolationPoints = self.rRaw.shape[1]
        stride = 30 # plot every 30th point to reduce the number of points plotted

        angleArray = np.linspace(0, 2*np.pi, interpolationPoints, endpoint=False)
        x_all = self.rRaw * np.cos(angleArray)  # shape (T, N)
        y_all = self.rRaw * np.sin(angleArray)  # shape (T, N)
        z_all = np.repeat(np.arange(T)[:, None], interpolationPoints, axis=1)  # shape (T, N)

        layout = go.Layout(
            autosize=False,
            width=1000,
            height=1000,
            xaxis=go.layout.XAxis(linecolor="black", linewidth=1, mirror=True),
            yaxis=go.layout.YAxis(linecolor="black", linewidth=1, mirror=True),
            margin=go.layout.Margin(l=50, r=50, b=100, t=100, pad=4),
        )

        fig = go.Figure()
        fig.add_trace(go.Surface(
            z=z_all[::stride]/60, x=x_all[::stride], y=y_all[::stride],
            colorscale='Plasma', colorbar=dict(title='Time [s]'), opacity=0.9
        ))
        fig.update_layout(
            title='Shapes as function of time',
            scene=dict(xaxis_title=r'x', yaxis_title=r'y', zaxis_title='time [s]')
        )
        fig.write_html(rf'{path}shape.html')

        x_all = np.array([angleArray]*T)  # shape (T, N)
        y_all = self.rRaw # shape (T, N)

        layout = go.Layout(
            autosize=False,
            width=1000,
            height=1000,
            xaxis=go.layout.XAxis(linecolor="black", linewidth=1, mirror=True),
            yaxis=go.layout.YAxis(linecolor="black", linewidth=1, mirror=True),
            margin=go.layout.Margin(l=50, r=50, b=100, t=100, pad=4),
        )
        fig = go.Figure()
        fig.add_trace(go.Surface(
            z=z_all[::stride]/60, x=x_all[::stride], y=y_all[::stride],
            colorscale='Plasma', colorbar=dict(title='Time [s]'), opacity=0.9
        ))
        fig.update_layout(
            title='Shapes as function of time',
            scene=dict(xaxis_title=r'$\theta$', yaxis_title=r'$r(\theta, t)$', zaxis_title='time [s]')
        )
        fig.write_html(rf'{path}allRs.html')

    def figMeanShape(self, path):
        meanShapeQs = fft.rfft(self.meanShape, norm='forward') # deviations from the mean as a function of q now rather than theta
        interpolationPoints = self.meanShape.shape[0]
        angleArray = np.linspace(0, 2*np.pi, interpolationPoints, endpoint=False) #Note that we assume angles are increasing

        coords = np.zeros((interpolationPoints, 2))
        for i, angle in enumerate(angleArray):
            xyz = self.meanShape[i]*np.array([np.cos(angle),np.sin(angle)])
            coords[i] = xyz
            if self.GSD is not None:
                coords[i] *= self.GSD

        x, y = coords[:, 0], coords[:, 1]
        fig, axs = plt.subplots(1, 3, figsize=figSizeThreePanel, tight_layout=True)
        axs[0].set_title('Mean shape')
        axs[0].scatter(x, y, s=1)
        axs[0].autoscale() #to accomodate all data points
        axs[0].set_aspect('equal', adjustable='datalim')
        axs[0].set_xlabel('Position (m.)')
        axs[0].set_ylabel('Position (m.)')
        qAbs = np.abs(meanShapeQs)
        normalizer = np.sum(qAbs)
        qAbs = qAbs/normalizer

        for i in range(1, 3):
            axs[i].set_title('Mean shape Fourier coefficients')
            axs[i].set_xlabel(r'Mode number $n$')
            axs[i].set_ylabel(r'Relative size of $|\langle r_n \rangle$|')
            axs[i].plot(qAbs)
            axs[i].set_yscale('log')
            axs[i].grid(True)

        axs[1].axhline(0.25/normalizer, color='k', linestyle='--') # the amplitude of a pure mode of amplitude equalling one pixel 
        axs[1].axhline(0.25/(normalizer*interpolationPoints), color='k', linestyle='--') # the amplitude of a delta function of amplitude equalling one pixel
        axs[1].set_xscale('log')
        axs[2].set_xlim(0, 20) #zoom in on the first 20 modes

        plt.savefig(rf'{path}shapes')
        plt.close(fig)
    
    def figMorphology(self):
        meanShapeQs = fft.rfft(self.meanShape, norm='forward') # deviations from the mean as a function of q now rather than theta
        interpolationPoints = self.meanShape.shape[0]
        angleArray = np.linspace(0, 2*np.pi, interpolationPoints, endpoint=False) #Note that we assume angles are increasing

        movingSum = 0
        movingAverage = np.zeros((self.iterations, interpolationPoints//2 + 1), dtype=np.complex128)
        movingSumAbs = 0
        movingAverageAbs = np.zeros((self.iterations, interpolationPoints//2 + 1))
        for i in range(self.iterations):
            rQs = fft.rfft(self.rRaw[i], norm='forward')
            movingSum += rQs
            movingAverage[i] = movingSum / (i + 1)
            movingSumAbs += np.abs(rQs)**2
            movingAverageAbs[i] = movingSumAbs / (i + 1)

        coords = np.zeros((interpolationPoints, 2))
        for i, angle in enumerate(angleArray):
            xyz = self.meanShape[i]*np.array([np.cos(angle),np.sin(angle)])
            coords[i] = xyz
            if self.GSD is not None:
                coords[i] *= self.GSD

        x, y = coords[:, 0], coords[:, 1]
        fig, axs = plt.subplots(2, 3, figsize = (18,12), constrained_layout=True)
        axs[0,0].set_title('Mean shape')
        axs[0,0].scatter(x, y, s=1)
        axs[0,0].autoscale() #to accomodate all data points
        axs[0,0].set_aspect('equal', adjustable='datalim')
        axs[0,0].set_xlabel('Position (m)')
        axs[0,0].set_ylabel('Position (m)')

        qAbs = np.abs(meanShapeQs)
        normalizer = np.sum(qAbs)
        qAbs = qAbs/normalizer
        modesToShow = 20
        axs[0,1].plot(qAbs**2)
        axs[0,2].plot(qAbs[0:modesToShow]**2)
        for i in range(1, 3):
            axs[0, i].set_title(r'Mean shape: Relative size of $|\langle r_n \rangle|$')
            axs[0, i].set_xlabel(r'Mode number $n$')
            axs[0, i].set_ylabel(r'$\frac{{|\langle r_n \rangle|^2}}{{|\langle r_0 \rangle|^2}}$')  
            axs[0, i].set_yscale('log')
            axs[0, i].grid(True)
        axs[0, 1].set_xscale('log')
        axs[0, 1].axhline((0.25/normalizer)**2, color='k', linestyle='--') # the amplitude of a pure mode of amplitude equalling one pixel 
        axs[0, 1].axhline((0.25/(normalizer*interpolationPoints))**2, color='k', linestyle='--') # the amplitude of a delta function of amplitude equalling one pixel

        qs = [0, 1, 2, 3, 4, 10, 20, self.modeMax]
        for q in qs:
            if q == 1:
                axs[1,0].plot(self.tSequence, np.abs(movingAverage[:, q])**2, label=f'q = {q}', linestyle=':')
                axs[1,1].plot(self.tSequence, movingAverageAbs[:, q], label=f'q = {q}', linestyle=':')
            else:
                axs[1,0].plot(self.tSequence, np.abs(movingAverage[:, q])**2, label=f'q = {q}')
                axs[1,1].plot(self.tSequence, movingAverageAbs[:, q], label=f'q = {q}')
        for i in range(2):
            axs[1,i].set_yscale('log')
            axs[1,i].legend()
            axs[1,i].grid(True)
            axs[1,i].set_xlabel('Time T')

        axs[1, 0].set_ylabel(r'$|\langle r_n \rangle_T|^2$')  
        axs[1, 1].set_ylabel(r'$\langle |r_n|^2 \rangle_T$')  
        axs[1, 0].set_title(r'Mean shape convergence')
        axs[1, 1].set_title(r'Typical shape convergence')

        toFit = (movingAverageAbs[-1, :]/movingAverageAbs[-1, 0])[2:]
        qArray = np.arange(2, interpolationPoints//2 + 1)
        cut = toFit.shape[0] // 2
        coef2, power2 = fitPowerLaw(qArray[0:cut], toFit[0:cut])
        axs[1,2].plot(qArray, coef2 * qArray**power2, label= rf"{coef2:.1e}$q^{{{power2:.1f}}}$", linestyle='--', color='r')
        coef2, power2 = fitPowerLaw(qArray[cut:], toFit[cut:])
        axs[1,2].plot(qArray, coef2 * qArray**power2, label= rf"{coef2:.1e}$q^{{{power2:.1f}}}$", linestyle='--', color='g')
        axs[1,2].plot(movingAverageAbs[-1, :]/movingAverageAbs[-1, 0])

        axs[1,2].legend()
        axs[1,2].set_yscale('log')
        axs[1,2].set_xscale('log')
        axs[0, i].set_ylabel(r'$\frac{{\langle |r_n|^2 \rangle|}}{{\langle |r_0|^2 \rangle}}$')  
        axs[1,2].grid(True)
        axs[1,2].axhline((0.25/normalizer)**2, color='k', linestyle='--') # the amplitude of a pure mode of amplitude equalling one pixel 
        axs[1,2].axhline((0.25/(normalizer*interpolationPoints))**2, color='k', linestyle='--') # the amplitude of a delta function of amplitude equalling one pixel
        axs[1, 2].set_xlabel(r'Mode number $n$')
        axs[1, 2].set_ylabel(r'$\frac{{\langle |r_n|^2 \rangle}}{{|\langle |r_0|^2 \rangle}}$') 
        axs[1, 2].set_title(r'Typical shape - roughness exponent')
        return fig, axs

    def figAutoCorrelations(self, path, particularQs = []): 
        counter, until = 0, 0 #tracking for loop
        r, c = 2, 3 #rows and columns
        plotTitle = f"Time-correlations $C_n(t) = \\langle \\Delta_n(\\tau)\\Delta^*_n(t+\\tau) \\rangle_\\tau${self.characteristicString}"
        while until != -1:
            if counter + r*c < self.modeMax:
                until = counter + r*c
            else:
                until = -1
            fig, axs = plt.subplots(r, c, constrained_layout=True, figsize=(18,12))
            fig.suptitle(plotTitle)
            correlations = self.correlations[counter:until]
            correlations = correlations/correlations[:,[0]]
            fittedTimes = self.fittedTimes[counter:until]
            fitters = self.fittingFunctions[counter:until]

            plotUntils = np.minimum(self.iterations*np.ones(fittedTimes.shape[0]), 1.8*fittedTimes).astype(int) #minimum should not be larger than self.iterations
            plotOptions = {'deviations': self.correlationDeviations[counter:until]}
            plotAutocorrelations(axs.flat, self.dt, correlations, fittedTimes, fitters, plotUntils, 800, **plotOptions)
            for i, ax in enumerate(axs.flat):
                ax.set_xlabel(f"Mode {counter + i}")

            plt.savefig(f'{path}_q{counter}to{counter + r*c-1}')
            plt.close()
            counter += r*c

        for q in particularQs:
            fig, ax = plt.subplots(constrained_layout=True, figsize=figSize)
            fig.suptitle(plotTitle)
            correlations = self.correlations[q]
            correlations = correlations/correlations[0]
            fittedTimes = self.fittedTimes[q]
            fitters = self.fittingFunctions[q]

            plotUntils = np.minimum(self.iterations, 1.8*fittedTimes).astype(int)
            plotOptions = {'deviations': self.correlationDeviations[q][0:plotUntils]}
            plotAutocorrelation(ax, self.tSequence[0:plotUntils], correlations[0:plotUntils], fittedTimes, fitters[0:plotUntils], 800, **plotOptions)
            ax.set_ylabel(r"$C_n(t)$")

            ax.set_xlabel("Time")
            ax.set_xlim(0, plotUntils)
            plt.savefig(f'{path}corr_q{q}')
            plt.close()

    def figPower(self):
        qArray = np.arange(2, self.modeMax, dtype=float) # mode numbers
        amps = self.correlations[2:,0].real #it is already real but added for safety.

        fig, ax = plt.subplots(constrained_layout=True, figsize=figSize)
        # Other alternative is 
        # latex_expr = r"$C_n(0) = \langle \Delta_n(\tau)\Delta^*_n(\tau) \rangle_t$"
        # plt.suptitle(f"Power function {latex_expr} where <R> = {self.meanRadius:.2f}")
        plt.suptitle(f"Power function $C_n(0) = \\langle \\Delta_n(\\tau)\\Delta^*_n(\\tau) \\rangle_\\tau${self.characteristicString}")
        plt.loglog(qArray, amps, label = "Equal time correlation ±1 Std Dev", color='black')
        coef1, power1 = fitPowerLawLinear(qArray[5:25], amps[5:25])
        plt.loglog(qArray, coef1 * qArray**(power1), label = rf"{coef1:.1e}$n^{{{power1:.1f}}}$", linestyle='--', color='r')
        coef2, power2 = fitPowerLaw(qArray[25:], amps[25:])
        ax.plot(qArray, coef2 * qArray**(power2), label = rf"{coef2:.1e}$n^{{{power2:.1f}}}$", linestyle='--', color='g')

        plt.legend()
        devs = abs(self.correlationDeviations[2:,0]) #always skip 0 and 1 mode for plotting
        plt.fill_between(qArray, amps - devs, amps + devs, color='black', alpha = 0.2)
        plt.ylabel("$C_n(0)$")
        plt.xlabel("Mode number $n$")

        self.giveSecondAxisWrapper(ax)
        return fig, ax
    
    def getDispersionFormula(self, normalizeBy = None):
        if normalizeBy == 'area':
            dispersionFormula = r"$\frac{\langle|h(q,\omega)|^2\rangle}{\sum_\omega \langle|h(q,\omega)|^2\rangle}$"
        elif normalizeBy == 'max':
            dispersionFormula = r"$\frac{\langle|h(q,\omega)|^2\rangle}{\max_\omega \langle|h(q,\omega)|^2\rangle}$"
        else:
            dispersionFormula = r"$\langle|h(q,\omega)|^2\rangle$"
        return dispersionFormula
    
    def figDispersion(self, normalizeBy = 'area', type = None):
        dispersionFormula = self.getDispersionFormula(normalizeBy)
        if type is None:
            (dispersion, frequenciesSorted) = dispersionCalculation(self.correlations, samplingRate = 1/self.dt, normalizeBy = normalizeBy, fractionToTake = 0.5) #sampling rate is 1 for simulations and 60 for experiments
        elif type == 'welch':
            if self.returnType() == 'experiment':
                sig = self.hQs[:,:self.modeMax]
            else:
                sig = self.hQs[:,:self.modeMax].conj() #conjugate for simulations
            dispersion, frequenciesSorted = dispersionCalculationWelch(sig, samplingRate = 1/self.dt, normalizeBy = normalizeBy, segment = 4)
        yLabel = r"Frequency $\omega$ (Hz)" if self.returnType() == 'experiment' else r"Frequency $\omega$ (iteration inverse)"
        plotOptions = {
            'title': f"Dispersion {dispersionFormula}{self.characteristicString}",
            'xlabel': "Mode number $n$",
            'ylabel': yLabel
        }
        fig, ax = plt.subplots(constrained_layout=True, figsize=figSize)
        ax = plotDispersion(ax, dispersion, frequenciesSorted, **plotOptions)
        self.giveSecondAxisWrapper(ax)
        return fig, ax

    def figDispersionSlices(self, path, normalizeBy = 'area', particularQs = [], additionalTypes = []):
        dispersionSliceFormula = r"$\langle|h(q,\omega)|^2\rangle$" 
        xLabel = r"Frequency $\omega$ (Hz)" if self.returnType() == 'experiment' else r"Frequency $\omega$ (iteration inverse)" #TODO: Check if this is off by a factor of 2pi
        fracToTake = 0.5 # fraction of the frequencies to take for the dispersion slice
        (dispersion, frequenciesSorted) = dispersionCalculation(self.correlations, samplingRate = 1/self.dt, normalizeBy = normalizeBy, fractionToTake = fracToTake) #sampling rate is 1 for simulations and 60 for experiments

        totQs = len(particularQs)

        params = {} # for naive dispersion fit
        params['naive'] = [] # naive dispersion fit parameters
        for typeType in additionalTypes:
            if typeType['typeName'] == 'normalizedWelch':
                params['normalizedWelch'] = [] # normalized Welch dispersion fit parameters

        counter, until = 0, 0 #tracking for loop
        r, c = 2, 2 #rows and columns
        plotTitle = f"Dispersion slice {dispersionSliceFormula} for {self.characteristicString}"
        while until != -1:
            if counter + r*c < totQs:
                until = counter + r*c
            else: # this is the last plot
                until = -1
            fig, axs = plt.subplots(r, c, constrained_layout=True, figsize=(18,12))
            fig.suptitle(plotTitle)
            for i, ax in enumerate(axs.flat):
                if counter + i < totQs:
                    q = particularQs[counter + i]
                    plotOptions = {
                        'title': f"Mode no. {q}",
                        'xlabel': xLabel,
                        'ylabel': dispersionSliceFormula,
                        'label': f'Naive with fraction {fracToTake:.2f}'
                        }
                    ax, start, end = plotDispersionSlice(ax, dispersion[:, q], frequenciesSorted, **plotOptions)
                    ax.set_yscale('log')
                    xxx = frequenciesSorted[start:end]
                    yyy = dispersion[start:end, q]
                    if counter == 0:
                        guess = [q*2*np.pi*self.flockSpeed/self.meanRadius, 1, 1e-02]
                    else:
                        guess = params['naive'][-1]
                    fittingParams, _ = fitDispersion(xxx, yyy, guess, func = 'normalizedLorentzianGeneral', diffBy = 'log')
                    ax.plot(xxx, normalizedLorentzianGeneral(xxx, *fittingParams), linestyle = ':', label=eqnNormalizedLorentzianGeneral(*fittingParams))
                    params['naive'].append(fittingParams)
                    # fittingParams, _ = fitDispersion(xxx, yyy, [guess[0], guess[2]], func = 'normalizedLorentzian', diffBy = 'log')
                    # ax.plot(xxx, normalizedLorentzian(xxx, *fittingParams), linestyle = ':', label=eqnNormalizedLorentzian(*fittingParams))
                    
                    for typeType in additionalTypes:
                        if self.returnType() == 'experiment':
                            signal = np.conj(self.hQs[:, q])
                        else:
                            signal = self.hQs[:, q]
                        signal = signal.reshape(signal.shape[0], 1)
                        if typeType['typeName'] == 'normalizedWelch':
                            (disp, freqs) = normalizedDispersionWelch(signal, samplingRate = 1/self.dt, normalizeBy = normalizeBy)
                            ax.plot(freqs, disp, label = "nWelch with 8 segments", linestyle='-')
                            idx1 = np.searchsorted(freqs, frequenciesSorted[start], side="left")
                            idx2 = np.searchsorted(freqs, frequenciesSorted[end], side="right")
                            xxx = np.asarray(freqs[idx1:idx2], dtype=np.float64).flatten()
                            yyy = np.asarray(disp[idx1:idx2], dtype=np.float64).flatten()
                            if counter == 0:
                                guess = [q*2*np.pi*self.flockSpeed/self.meanRadius, 1, 1e-02]
                            else:
                                guess = params['normalizedWelch'][-1]
                            fittingParams, _ = fitDispersion(xxx, yyy, guess, func = 'normalizedLorentzianGeneral', diffBy = 'log')
                            ax.plot(xxx, normalizedLorentzianGeneral(xxx, *fittingParams), linestyle = ':', label=eqnNormalizedLorentzianGeneral(*fittingParams))
                            params['normalizedWelch'].append(fittingParams)
                        elif typeType['typeName'] == 'welch':
                            (disp, freqs) = dispersionCalculationWelch(signal.conj(), samplingRate = 1/self.dt, normalizeBy = normalizeBy)
                            ax.plot(freqs, disp, label = "welch with 8 segments", linestyle='-')

                    ax.legend()
                else:
                    plt.savefig(f'{path}dispersion_q{particularQs[counter]}to{particularQs[counter + i-1]}')
                    plt.close()
                    self.dispersionFitParams = params # store the dispersion fit parameters
                    return #break the loop if there are no more modes to plot
            plt.savefig(f'{path}dispersion_q{particularQs[counter]}to{particularQs[counter + r*c-1]}')
            plt.close()
            counter += r*c
        self.dispersionFitParams = params

    def figDispersionSlicesNew(self, path, normalizeBy = None, particularQs = []):
        dispersionSliceFormula = r"$\langle|h(q,\omega)|^2\rangle$" 
        xLabel = r"Frequency $\omega$ (Hz)" if self.returnType() == 'experiment' else r"Frequency $\omega$ (iteration inverse)" #TODO: Check if this is off by a factor of 2pi

        if self.returnType() == 'experiment':
            deltaQs = self.hQs
        else:
            deltaQs = np.conj(self.hQs) 

        nSegments = 8
        (dispersion, frequenciesSorted) = dispersionCalculationWelch(deltaQs, samplingRate = 1/self.dt, normalizeBy = normalizeBy, segment = nSegments, overlapFraction = 0.5)

        nSegments2 = 2
        (dispersion2, frequenciesSorted2) = dispersionCalculationWelch(deltaQs, samplingRate = 1/self.dt, normalizeBy = normalizeBy, segment = nSegments2, overlapFraction = 0.5)

        plotTitle = f"Dispersion slice {dispersionSliceFormula} for {self.characteristicString}"

        for modeNumber in particularQs:
            fig, ax = plt.subplots(constrained_layout=True, figsize=(8,8))
            fig.suptitle(plotTitle)
            plotOptions = {
                'title': f"Mode no. {modeNumber}",
                'xlabel': xLabel,
                'ylabel': dispersionSliceFormula,
                'label': f'Welch with {nSegments} segments'
            }
            ax, startPoint, endPoint = plotDispersionSlice(ax, dispersion[:, modeNumber], 2*np.pi*frequenciesSorted, plotstyle = 'r-', **plotOptions)

            plotOptions = {
                'title': f"Mode no. {modeNumber}",
                'xlabel': xLabel,
                'ylabel': dispersionSliceFormula,
                'label': f'Welch with {nSegments2} segments'
            }
            ax, startPoint, endPoint = plotDispersionSlice(ax, dispersion2[:, modeNumber], 2*np.pi*frequenciesSorted2, plotstyle = 'g-', **plotOptions)

            ax.set_yscale('log')
            ax.legend()
            plt.savefig(f'{path}dispersion_mode_{modeNumber}')
            plt.close()

    def figDispersionParams(self):
        eqn = r"$\sim 1/(|\omega - \omega_0|^{{m}} + \gamma^{{m}})$"
        fig, axes = plt.subplots(1, 3, constrained_layout = True, figsize = (6*3,6))
        fig.suptitle(f"Fit parameters for dispersion {eqn}{self.characteristicString}")
        titles = [r'$\omega_0$', r'm', r'$\gamma$']
        for key in self.dispersionFitParams.keys():
            paramsTot = np.array(self.dispersionFitParams[key])
            qArray = np.arange(2, paramsTot.shape[0] + 2)
            for i, ax in enumerate(axes):
                if i == 0:
                    paramsTot[:,i] = paramsTot[:,i]*2*np.pi # manually fixing factor of 2*pi when converting frequency to angular frequency.
                ax.scatter(qArray, paramsTot[:,i], label=key)
                coef, power = fitPowerLaw(qArray, paramsTot[:,i])
                ax.plot(qArray, coef * qArray**power, linestyle='--', label= rf"{coef:.1e}$n^{{{power:.1f}}}$")
                ax.set_xlabel("Mode number $n$")
                ax.set_ylabel(titles[i])
        
        self.plotMeanSpeed(axes[0], qArray)

        for i in range(3):
            axes[i].legend()
            self.giveSecondAxisWrapper(axes[i])
        return fig, axes
    
    def figParams(self, mode = 'doubleExp'):
        qArray = np.arange(2, self.modeMax, dtype=float) # mode numbers
        fitParams = self.complexExpFitParams[2:]

        if mode == 'normalizedSingleExp':
            nAxes = 2
        else:
            nAxes = 3
        _, fittingFormula = getFittingFunction([], mode, *fitParams[0]) # unpack the list into a tuple
        parameterNames, bag = getParameterNames(mode)

        fig, axes = plt.subplots(1, nAxes, constrained_layout = True, figsize = (6*nAxes,6))
        fig.suptitle(f"Fit parameters for {fittingFormula}{self.characteristicString}")
        plotOptions = {"xlabel": "Mode number $n$"}
        plotParams2(axes, qArray, fitParams, mode, **plotOptions)
        
        if mode == 'normalizedSingleExp' or mode == 'singleExp':
            mid = self.modeMax // 2
            for ind in range(nAxes):
                ax = axes.flat[ind]
                coef1, power1 = fitPowerLaw(qArray[5:mid], fitParams[:,ind][5:mid])
                ax.plot(qArray, coef1 * qArray**(power1), label = rf"{coef1:.1e}$n^{{{power1:.1f}}}$", linestyle='--', color='r')
                coef1, power1 = fitPowerLaw(qArray[mid:], fitParams[:,ind][mid:])
                ax.plot(qArray, coef1 * qArray**(power1), label = rf"{coef1:.1e}$n^{{{power1:.1f}}}$", linestyle='--', color='g')
                ax.set_ylabel(parameterNames[ind])
        else:
            powerLawFits = [coef*(qArray**power) for coef, power in zip(self.fitParamsPowerLawCoefs, self.fitParamsPowers)]
            for axInd, indicesForAxis in enumerate(bag):
                for paramInd in indicesForAxis:
                    axes.flat[axInd].plot(qArray, powerLawFits[paramInd], label=rf'{self.fitParamsPowerLawCoefs[paramInd]:.1e} $n^{{{self.fitParamsPowers[paramInd]:.1f}}}$', linestyle='--')

        axToPlot = 0 if mode == 'normalizedSingleExp' else 1 # if normalized single exp, we plot mean speed on first axis, otherwise on second
        self.plotMeanSpeed(axes[axToPlot], qArray)

        for i in range(nAxes):
            axes[i].legend()
            self.giveSecondAxisWrapper(axes[i])
        return fig, axes

    def zeroTest(self, mode = 'normalizedSingleExp'):

        parameterNames, bag = getParameterNames(mode)
        nParams = len(parameterNames)

        qArray = np.arange(2, self.modeMax, dtype=float) # mode numbers
        mid = self.modeMax//2
        fitModeMin, fitModeMax = 5, mid
        fitPowers = [None]*nParams # guess for powers for the power law of each fitting parameter; None means best one will be chosen.
        
        cm = plt.rcParams["axes.prop_cycle"].by_key()["color"]

        if nParams == 2: # mode is normalized single exp
            fig, axs = plt.subplots(1,2, constrained_layout = True, figsize=(16, 10))
        else: # mode is normalized double exp
            fig, axs = plt.subplots(2,3, constrained_layout = True, figsize=(16, 10))

        for j, whichZero in enumerate([3,4,5,6,7]):
            self.analyzeCorrelations(whichZero, fitModeMin, fitModeMax, fitPowers, inits = None, mode = mode)
            powerLawFits = [coef*(np.arange(2, self.modeMax, dtype=float)**power) for coef, power in zip(self.fitParamsPowerLawCoefs, self.fitParamsPowers)]
            newInits = np.array(powerLawFits).transpose()
            self.analyzeCorrelations(whichZero, fitModeMin, fitModeMax, fitPowers, inits = newInits, mode = mode)

            fitParams = processParameters(self.complexExpFitParams, "byOmega", mode).copy()
            for i, ax in enumerate(axs.flat):
                ax.plot(qArray, fitParams[2:,i], 'o', color = cm[j], alpha = 0.3)
                coef1, power1 = fitPowerLaw(qArray[5:mid], fitParams[2:,i][5:mid])
                ax.plot(qArray, coef1 * qArray**(power1), label = rf"zero: {whichZero}, fit: {coef1:.1e}$n^{{{power1:.1f}}}$", linestyle='--', color = cm[j])
        for i, ax in enumerate(axs.flat):
            ax.set_ylabel(parameterNames[i])
            ax.set_xlabel("Mode number $n$")
            self.giveSecondAxisWrapper(ax)
            ax.legend()

        return fig, axs