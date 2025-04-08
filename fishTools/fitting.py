#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
from scipy.optimize import least_squares
import math
#from numba import njit

def complexExpSum(x, R1, R2, im, w1, lbda1, w2, lbda2):
    return ((R1+im*1j) * np.exp( 1j*w1*x -lbda1*x ) + (R2-im*1j) * np.exp( 1j*w2*x -lbda2*x ))

def singleExp(x, R, w, lbda):
    return R * np.exp(1j*w*x -lbda*x)

def singleExpFiniteWindow(x, durationDetails, R, w, lbda): #x is of form [0, dt, 2dt, ...]
    totalLength, zeroPoint, pointsToSkip = durationDetails

    if x[0] != 0:
        raise Exception("Time sequence does not start from zero")
    dt = (x[1] - x[0])/pointsToSkip #time steps in the original tSequence
    stopTime = totalLength*dt
    print(f"original dt {dt} and stop time at {stopTime}")
    #originalNormalizer = np.linspace(totalLength, 1, num=totalLength, endpoint=True)
    originalNormalizer = np.linspace(stopTime, 0, totalLength, endpoint=False)
    normalizer = originalNormalizer[0:zeroPoint][::pointsToSkip]

    term1 = 1
    term2 = -1/(2*lbda)
    term3 = np.exp(2*lbda*(x-stopTime))/(2*lbda)

    windowPart = (term2 + term3)/(normalizer)
    return R*np.exp(1j*w*x -lbda*x)*(term1 + windowPart)

"""
def theoryN(timeSeries):
    temp =  sigma**2 * np.exp((1j*q - gamma)* timeSeries)/(2*gamma)
    return temp

def theoryWindowN(timeSeries):
    #normalizer = (stopTime + dt - tSequence)
    normalizer = np.linspace(stopTime, 0, nSteps, endpoint=False)  # Generates [n, n-1, ..., 1], this is required because of scipy's generated fft.

    part1 = - sigma**2 * np.exp((1j*q - gamma)* timeSeries)/(4*gamma**2)
    part2 = sigma**2 * np.exp((1j*q + gamma)* timeSeries) *np.exp(-2*gamma*stopTime)/(4*gamma**2)
    theorySubtractedN = (part1 + part2)/normalizer
    return theoryN(timeSeries) + theorySubtractedN
"""
def formEquation(R1, R2, im, w1, lbda1, w2, lbda2):
    eqn = rf'$({R1+1j*im:.3e}) e^{{ ({1j*w1-lbda1:.3e}) \tau }} + ({R2-1j*im:.3e}) e^{{ ({1j*w2-lbda2:.3e}) \tau }}$'
    return eqn

def formEquationSingle(R, w, lbda):
    eqn = rf'${R:.3e} e^{{ ({1j*w-lbda:.3e}) \tau }} $'
    return eqn

# def residuals(params, x, y):
#     """
#     Returns the residuals (errors) between given y points and computed y points based on complexExpSum.
#     Used for scipy least_squares.

#     Parameters:
#         params: parameters for computing the complex exponential sum
#         x: array of x points
#         y: array of y points to which we fit

#     Returns:
#         residuals1d: a concatention of the real differences and the imaginary differences
#     """
#     diff = complexExpSum(x, *params) - y #difference between y points and prediction
#     residuals1d = np.empty(y.size*2, dtype=np.float64) #The residues is made up of the real and imaginary parts of the differences.
#     residuals1d[0:residuals1d.size:2] = diff.real #:2 at end -> every other element
#     residuals1d[1:residuals1d.size:2] = diff.imag
#     return residuals1d

# def fitZeroesFast(x, y, params0, whichZero:int, pointsToTake=None):
#     """
#     fits a sum of two exponentials on the function y(x). Instead of considering the full range of the function we consider only up to the whichZero'th zero. Instead of taking all points we take every nth point .

#     Parameters:
#         x
#         y
#         params0: initial guess for parameters
#         whichZero: integer describing which zero

#     Returns:
#         result from least_squares as well as the index i at which the whichZero'th zero occurs
#     """
#     constraint = ([-np.inf, -np.inf, -np.inf, -np.inf, 0, -np.inf, 0], np.inf) #to stop lambda from blowing up
#     count = 0
#     totalTime = x.shape[0]
#     for i in range(totalTime):
#         if count == whichZero or i==totalTime - 1:
#             break
#         if y.real[i]*y.real[i+1]<0: #change in sign
#             count+=1

#     n = math.ceil(i/pointsToTake) #Should not be zero. If 1, then has no effect.
#     newX = (x[0:i])[::n]
#     newY = (y[0:i])[::n]
#     result = least_squares(residuals, params0, args=(newX, newY), bounds = constraint, method='trf')
#     return (result, i)

# def getFit(x, y, whichZero:int, pointsToTake=None, initParams = None):
#     if initParams is None:
#         initParams = np.array([0.5, 0.5, 0.5, 1, 1, -1, 1]) #something quite random

#     (result, fittedTime) = fitZeroesFast(x, y, initParams, whichZero, pointsToTake)
#     complexExpFit = result.x
#     errorsFit = result.cost
#     fitter = complexExpSum(x, *complexExpFit)
#     eqn = formEquation(*complexExpFit)
#     return (complexExpFit, errorsFit, fittedTime, fitter, eqn)

# def getFitSingle(x, y, whichZero:int, pointsToTake=None, initParams = None):
#     if initParams is None:
#         initParams = np.array([0.5, 0.5, 0.5]) #something quite random

#     (result, fittedTime) = fitZeroesFastSingle(x, y, initParams, whichZero, pointsToTake)
#     complexExpFit = result.x
#     errorsFit = result.cost
#     fitter = singleExp(x, *complexExpFit)
#     eqn = formEquationSingle(*complexExpFit)
#     return (complexExpFit, errorsFit, fittedTime, fitter, eqn)

def processParameters(params, protocol):
    """
    Rearranges the fitting parameters of the two exponential fit according to given protocol
    """
    nParams = params.shape[0]
    if protocol == "byOmega": #exponential with larger omega should be the first exponential
        for i in range(nParams):
            if params[i][3] < params[i][5]:
                newParams = [params[i][1], params[i][0], -params[i][2], params[i][5], params[i][6], params[i][3], params[i][4]] #exchange the terms in the sum
                params[i] = np.array(newParams)
    elif protocol == "byAmplitude":
        for i in range(nParams): #exponential with larger amplitude should be the first exponential
            if params[i][0] < params[i][1]:
                newParams = [params[i][1], params[i][0], -params[i][2], params[i][5], params[i][6], params[i][3], params[i][4]] #exchange the terms in the sum
                params[i] = np.array(newParams)
    return params

# def fitZeroesFastSingle(x, y, params0, whichZero:int, pointsToTake=None):
#     """
#     fits a sum of two exponentials on the function y(x). Instead of considering the full range of the function we consider only up to the whichZero'th zero. Instead of taking all points we take every nth point .

#     Parameters:
#         x
#         y
#         params0: initial guess for parameters
#         whichZero: integer describing which zero

#     Returns:
#         result from least_squares as well as the index i at which the whichZero'th zero occurs
#     """
#     constraint = ([-np.inf, -np.inf, 0], np.inf) #to stop lambda from blowing up
#     count = 0
#     totalTime = x.shape[0]
#     for i in range(totalTime):
#         if count == whichZero or i==totalTime - 1:
#             break
#         if y.real[i]*y.real[i+1]<0: #change in sign
#             count+=1

#     n = math.ceil(i/pointsToTake) #Should not be zero. If 1, then has no effect.
#     newX = (x[0:i])[::n]
#     newY = (y[0:i])[::n]
#     result = least_squares(residualsSingle, params0, args=(newX, newY), bounds = constraint, method='trf')
#     return (result, i)

# def residualsSingle(params, x, y):
#     """
#     Returns the residuals (errors) between given y points and computed y points based on complexExpSum.
#     Used for scipy least_squares.

#     Parameters:
#         params: parameters for computing the complex exponential sum
#         x: array of x points
#         y: array of y points to which we fit

#     Returns:
#         residuals1d: a concatention of the real differences and the imaginary differences
#     """
#     diff = singleExp(x, *params) - y #difference between y points and prediction
#     residuals1d = np.empty(y.size*2, dtype=np.float64) #The residues is made up of the real and imaginary parts of the differences.
#     residuals1d[0:residuals1d.size:2] = diff.real #:2 at end -> every other element
#     residuals1d[1:residuals1d.size:2] = diff.imag
#     return residuals1d

def findNthZero(x, y, whichZero:int):
    count = 0
    totalTime = x.shape[0]
    y = y.real
    for i in range(totalTime):
        if count == whichZero or i==totalTime - 1:
            return i
        if y[i]*y[i+1]<0: #change in sign
            count+=1

#@njit
def findNthZero2(x, y, whichZero:int):
    count = 0
    totalTime = x.shape[0]
    for i in range(totalTime):
        if count == whichZero or i==totalTime - 1:
            return i
        if y.real[i]*y.real[i+1]<0: #change in sign
            count+=1

def fitZeroesFast(x, y, params0, whichZero:int, pointsToKeep=1000, mode='doubleExp'):
    """
    Fits a function on the data y(x). Instead of considering the full range of the function we crop up to the whichZero'th zero. Instead of sampling all points we take every nth point.

    Parameters:
        x
        y
        params0: initial guess for parameters
        whichZero: integer describing which zero
    Returns:
        result from least_squares as well as the index i at which the whichZero'th zero occurs
    """
    xLen = len(x)
    i = findNthZero(x, y, whichZero) #finds index of the x and y arrays where y has its Nth zero with N = whichZero

    pointsToSkip = math.ceil(i/pointsToKeep) #If pointsToSkip = 1, i.e. when pointsToKeep >= i, then has no effect.
    newX = (x[0:i])[::pointsToSkip]
    newY = (y[0:i])[::pointsToSkip]

    if mode == 'singleExp' or mode == 'singleExpFiniteWindow':
        constraint = ([-np.inf, -np.inf, 0], np.inf) #0 is the constraint on lambda to stop lambda from blowing up
    elif mode =='doubleExp':
        constraint = ([-np.inf, -np.inf, -np.inf, -np.inf, 0, -np.inf, 0], np.inf) #to stop lambda from blowing up
    if mode == 'singleExp' or mode == 'doubleExp':
        argsToPass = (newX, newY, mode)
    elif mode == 'singleExpFiniteWindow':
        durationDetails = (xLen, i, pointsToSkip)
        argsToPass = (newX, newY, mode, durationDetails) #window fit also takes info about data length
    result = least_squares(residuals, params0, args=argsToPass, bounds = constraint, method='trf')
    return (result, i)

def residuals(params, x, y, mode='doubleExp', otherInfo = None):
    """
    Returns the residuals (errors) between given y points and computed y points based on mode used. Used for scipy least_squares.

    Parameters:
        params: parameters for computing the complex exponential sum
        x: array of x points
        y: array of y points to which we fit
    Returns:
        residuals1d: a concatention of the real differences and the imaginary differences
    """
    if mode == 'singleExp':
        diff = singleExp(x, *params) - y #difference between y points and prediction
    elif mode == 'singleExpFiniteWindow':
        diff = singleExpFiniteWindow(x, otherInfo, *params) - y #difference between y points and prediction
    elif mode =='doubleExp':
        diff = complexExpSum(x, *params) - y #difference between y points and prediction
    residuals1d = np.empty(y.size*2, dtype=np.float64) #The residues is made up of the real and imaginary parts of the differences.
    residuals1d[0:residuals1d.size:2] = diff.real #:2 at end -> means we are adding at every other element
    residuals1d[1:residuals1d.size:2] = diff.imag # in this way we have residuals = [ diffReal[0], diffImag[0], diffReal[1], diffImag[1], ...]
    return residuals1d

def getFit(x, y, whichZero:int, pointsToKeep:int=1000, initParams = None, mode='doubleExp'):
    """
    This is the master function that needs to be called. Fits y(x) with a function depending on mode selected.

    Parameters:
        x: arraylike, should start from zero otherwise some parts of the code fail.
        y: arraylike
        whichZero: integer value of the number of zeros of y(x) until which we shall crop the function for fitting. If whichZero = 2, the data is cropped after second zero.
        pointsToKeep: To fit faster, instead of passing the full (x,y) data we can sample pointsToKeep number of points at equal intervals. Handy when function is very smooth with small variations.
        initParams: Initial guess of the parameters.
        mode: Kind of function to fit.
    Returns:
        A tuple of values with:
            ComplexExpFit: Fitting parameters computed using least squares
            errorsFit: Total error in fitting
            fittedTime: Array index value until which we cropped the data for fitting
            fitter: The function that fits
            eqn: Equation in Tex describing this function
    """
    if not len(x) == len(y):
        raise ValueError(f"len(x) = {len(x)} and len(y) = {len(y)}. They should be equal")
    if initParams is None:
        if mode == 'singleExp' or mode == 'singleExpFiniteWindow':
            initParams = np.array([0.5, 0.5, 0.5]) #something quite random
        elif mode =='doubleExp':
            initParams = np.array([0.5, 0.5, 0.5, 1, 1, -1, 1]) #something quite random
    (result, fittedTime) = fitZeroesFast(x, y, initParams, whichZero, pointsToKeep, mode)
    complexExpFit = result.x
    errorsFit = result.cost
    if mode == 'singleExp':
        fitter = singleExp(x, *complexExpFit)
        eqn = formEquationSingle(*complexExpFit)
    elif mode == 'singleExpFiniteWindow':
        durationDetails = (len(x), len(x), 1) # we want fitted function for the whole length and at all points
        fitter = singleExpFiniteWindow(x, durationDetails, *complexExpFit)
        eqn = formEquationSingle(*complexExpFit)
    elif mode == 'doubleExp':
        fitter = complexExpSum(x, *complexExpFit)
        eqn = formEquation(*complexExpFit)
    return (complexExpFit, errorsFit, fittedTime, fitter, eqn)

def fitPowerLaw(x, y, n):
    """
    Fits a power law of the form y = ax^n to a list of (x, y) points.

    Parameters:
        List of (x, y) points.
        n (float): Exponent of the power law (can be positive or negative or zero).
    Returns:
        coef (float): Coefficient of the power law.
    """
    # Avoid division by zero or invalid operations for negative exponents
    if n < 0:
        x = x[x != 0]  # Remove points where x = 0
        y = y[x != 0]
    # Calculate the coefficient a using the formula: a = sum(x^n * y) / sum(x^(2n))
    coef = np.sum(x**n * y) / np.sum(x**(2 * n))
    return coef