#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
from scipy.optimize import least_squares, curve_fit
import math
from scipy.stats import linregress

def getNParams(mode):
    """
    Returns the number of parameters for the given mode.
    """
    if mode == 'singleExp':
        return 3  # R, omega, lambda
    elif mode == 'normalizedSingleExp':
        return 2  # omega, lambda
    elif mode == 'doubleExp':
        return 7  # R1, R2, im, omega1, lambda1, omega2, lambda2
    elif mode == 'normalizedDoubleExp':
        return 6  # R, im, omega1, lambda1, omega2, lambda2
    else:
        raise ValueError(f"Unknown mode: {mode}")

def getFittingFunction(x, mode, *params):
    if mode == 'singleExp': # The parameters are R, omega, lambda
        if len(x) == 0: #fake value to get symbolic equation
            return 0, r"$R e^{{ (i\omega-\lambda) t }}$"
        functionValues = params[0] * np.exp(1j * params[1] * x - params[2] * x)
        eqn = rf'${params[0]:.3e} e^{{ ({1j*params[1]-params[2]:.3e}) \tau }} $'
    elif mode == 'normalizedSingleExp': # The parameters are omega, lambda
        if len(x) == 0: #fake value to get symbolic equation
            return 0, r"$e^{{ (i\omega-\lambda) t }}$"
        functionValues = np.exp(1j * params[0] * x - params[1] * x)
        eqn = rf'$e^{{ ({1j*params[0]-params[1]:.3e}) \tau }} $'
    elif mode == 'doubleExp': # The parameters are R1, R2, im, omega1, lambda1, omega2, lambda2
        if len(x) == 0: #fake value to get symbolic equation
            return 0, r"$(R_1+i I) e^{{ (i\omega_1-\lambda_1) t }} + (R_2-iI) e^{{ (i\omega_2-\lambda_2) t }}$"
        C1 = params[0] + 1j * params[2]
        C2 = params[1] - 1j * params[2]
        functionValues = (C1 * np.exp(1j * params[3] * x - params[4] * x) + C2 * np.exp(1j * params[5] * x - params[6] * x))
        eqn = rf'$({C1:.3e}) e^{{ ({1j*params[3]-params[4]:.3e}) \tau }} + ({C2:.3e}) e^{{ ({1j*params[5]-params[6]:.3e}) \tau }}$'
    elif mode == 'normalizedDoubleExp': # The parameters are R, im, omega1, lambda1, omega2, lambda2
        if len(x) == 0: #fake value to get symbolic equation
            return 0, r"$(R+i I) e^{{ (i\omega_1-\lambda_1) t }} + (1-R-iI) e^{{ (i\omega_2-\lambda_2) t }}$"
        C1 = params[0] + 1j * params[1]
        C2 = 1 - params[0] - 1j * params[1]
        functionValues = (C1 * np.exp(1j * params[2] * x - params[3] * x) + C2 * np.exp(1j * params[4] * x - params[5] * x))
        eqn = rf'$({C1:.3e}) e^{{ ({1j*params[2]-params[3]:.3e}) \tau }} + ({C2:.3e}) e^{{ ({1j*params[4]-params[5]:.3e}) \tau }}$'
    return functionValues, eqn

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
    if whichZero == 0: # if zero is provided it means take the full signal.
        i = len(x)
        pointsToSkip = 1
    else:
        i = findNthZero(x, y, whichZero) #finds index of the x and y arrays where y has its Nth zero with N = whichZero
        pointsToSkip = math.ceil(i/pointsToKeep) #If pointsToSkip = 1, i.e. when pointsToKeep >= i, then has no effect.

    newX = (x[0:i])[::pointsToSkip]
    newY = (y[0:i])[::pointsToSkip]

    #0 is the constraint on lambda(s) to stop it from blowing up; other parameters have no constraints (-np.inf)
    if mode == 'singleExp':
        constraint = ([-np.inf, -np.inf, 0], np.inf) 
    elif mode == 'normalizedSingleExp':
        constraint = ([-np.inf, 0], np.inf)
    elif mode =='doubleExp':
        constraint = ([-np.inf, -np.inf, -np.inf, -np.inf, 0, -np.inf, 0], np.inf) 
    elif mode == 'normalizedDoubleExp': # R, im, omega1, lambda1, omega2, lambda2
        boundForAmp = 10
        constraint = ([-boundForAmp, -boundForAmp, -np.inf, 0, -np.inf, 0], [boundForAmp, boundForAmp, np.inf, np.inf, np.inf, np.inf])
        for jj in range(2):
            params0[jj] = 0.99*boundForAmp if params0[jj] > boundForAmp else params0[jj] # Ensure the initial guess for R is within bounds
            params0[jj] = -0.99*boundForAmp if params0[jj] < -boundForAmp else params0[jj]
    argsToPass = (newX, newY, mode)
    result = least_squares(residualsForTimeCorrelation, params0, args = argsToPass, bounds = constraint, method='trf')
    return (result, i)

def getFit(x, y, whichZero:int, pointsToKeep:int=5000, initParams = None, mode = 'doubleExp'):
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
    if initParams is None: #something quite random
        if mode == 'singleExp':
            initParams = np.array([0.5, 0.5, 0.5]) 
        elif mode == 'normalizedSingleExp':
            initParams = np.array([0.5, 0.5])
        elif mode =='doubleExp':
            initParams = np.array([0.5, 0.5, 0.5, 1, 1, -1, 1])
        elif mode == 'normalizedDoubleExp': 
            initParams = np.array([0.5, 0.5, 1, 1, -1, 1])
    (result, fittedTime) = fitZeroesFast(x, y, initParams, whichZero, pointsToKeep, mode)
    complexExpFit = result.x
    errorsFit = result.cost
    fittingFunctionValues, eqn = getFittingFunction(x, mode, *complexExpFit)
    return (complexExpFit, errorsFit, fittedTime, fittingFunctionValues, eqn)

def processParameters(params, protocol, mode = 'doubleExp'):
    """
    Rearranges the fitting parameters of the two exponential fit according to given protocol.
    If protocol is "byOmega", the exponential with larger omega should be the first exponential.
    If protocol is "byAmplitude", the exponential with larger amplitude should be the first exponential.
    """
    nParams = params.shape[0]
    for i in range(nParams):
        if mode == 'doubleExp':
            if (protocol == "byOmega" and params[i][3] < params[i][5]) or (protocol == "byAmplitude" and params[i][0] < params[i][1]): 
                newParams = [params[i][1], params[i][0], -params[i][2], params[i][5], params[i][6], params[i][3], params[i][4]] #exchange the terms in the sum
                params[i] = np.array(newParams)
        elif mode == 'normalizedDoubleExp':
            def exchangeParams(p):
                return [1 - p[0], -p[1], p[4], p[5], p[2], p[3]] #exchange the terms in the sum
            if (protocol == "byOmega" and params[i][2] < params[i][4]) or (protocol == "byAmplitude" and params[i][0] < 1 - params[i][0]): 
                newParams = exchangeParams(params[i])
                params[i] = np.array(newParams)
            elif protocol == "byFullAmplitude":
                fullAmp1 = np.sqrt(params[i][0]**2 + params[i][1]**2)
                fullAmp2 = np.sqrt((1 - params[i][0])**2 + params[i][1]**2)
                if fullAmp1 < fullAmp2:
                    newParams = exchangeParams(params[i])
                    params[i] = np.array(newParams)
    return params

def findNthZero(x, y, whichZero:int):
    count = 0
    totalTime = x.shape[0]
    y = y.real
    for i in range(totalTime):
        if count == whichZero or i == totalTime - 1:
            return i
        if y[i]*y[i+1]<0: #change in sign
            count+=1

def residualsForTimeCorrelation(params, x, y, mode = 'doubleExp'):
    """
    Returns the residuals (errors) between given y points and computed y points based on mode used. Used for scipy least_squares.

    Parameters:
        params: parameters for computing the complex exponential sum
        x: array of x points
        y: array of y points to which we fit
    Returns:
        residuals1d: a concatention of the real differences and the imaginary differences
    """
    fittingFunctionValues, _ = getFittingFunction(x, mode, *params)
    diff = fittingFunctionValues - y #difference between y points and prediction
    residuals1d = np.empty(y.size*2, dtype=np.float64) #The residues is made up of the real and imaginary parts of the differences.
    residuals1d[0:residuals1d.size:2] = diff.real #:2 at end -> means we are adding at every other element
    residuals1d[1:residuals1d.size:2] = diff.imag # in this way we have residuals = [ diffReal[0], diffImag[0], diffReal[1], diffImag[1], ...]
    return residuals1d

### power law

def power_law(x, c, n):
    return c * np.power(x, n)

def fitPowerLaw(x, y, power = None, fixedPower = False, coefPositive = False):
    """
    Fits a power law of the form y = ax^n to a list of (x, y) points. If n is not provided, it will be estimated from the data using linear regression on the log-log scale.

    Parameters:
        List of (x, y) points.
        n (float): Exponent of the power law (can be positive or negative or zero).
    Returns:
        coef (float): Coefficient of the power law.
    """
    upperBound = 4.0 #don't allow power larger than bounds so that initial guess for fitting is not too far off
    lowerBound = -6.0
    mask = x > 0
    x = x[mask]  # Remove points where x < 0 to Avoid division by zero or invalid operations involving log
    y = y[mask]

    if not fixedPower:
        guessPower = 1.0 if power is None or power == 0 else power
        yFit = y/y[0] # Normalize y to avoid numerical issues
        try:
            popt, _ = curve_fit(power_law, x, yFit, p0 = [1/(x[0]**guessPower), guessPower], method='trf', loss='soft_l1', f_scale = 1.0) #soft l1 loss function to reduce the influence of outliers
            coef, power = popt
            coef = coef * y[0]  # Adjust coefficient to match the original scale
            if power > upperBound:
                power = upperBound
            if power < lowerBound:
                power = lowerBound
        except RuntimeError as e:
            print(f"Fit failed trying linear: {e}")
            coef, power = fitPowerLawLinear(x, y, power, fixedPower, coefPositive)
    else:
        # Calculate the coefficient a using the formula: a = sum(x^n * y) / sum(x^(2n))
        if power is None:
            raise ValueError("Power must be provided if fixedPower is True")
        coef = np.sum(x**power * y) / np.sum(x**(2 * power))
        if coefPositive and coef < 0:
            print("Coefficient is negative, setting to zero")
            coef = 0
    return (coef, power)

def fitPowerLawLinear(x, y, power = None, fixedPower = False, coefPositive = False): #sometimes gives terrible fits because data is noisy but never fails
    """
    Fits a power law of the form y = ax^n to a list of (x, y) points. If n is not provided, it will be estimated from the data using linear regression on the log-log scale.

    Parameters:
        List of (x, y) points.
        n (float): Exponent of the power law (can be positive or negative or zero).
    Returns:
        coef (float): Coefficient of the power law.
    """
    upperBound = 6.0 #don't allow power larger than bounds so that initial guess for fitting is not too far off
    lowerBound = -6.0
    mask = x > 0
    x = x[mask]  # Remove points where x < 0 to Avoid division by zero or invalid operations involving log
    y = y[mask]
    if not fixedPower:
        slope, intercept, _, _, _ = linregress(np.log(x), np.log(np.abs(y))) #we lose sign here but correct it later
        power = slope
        coef = np.exp(intercept)
        if np.sum(y < 0) > np.sum(y >= 0): # Determine dominant sign of y
            coef *= -1  # Flip sign if most y values are negative
        if power > upperBound:
            power = upperBound
        if power < lowerBound:
            power = lowerBound
    else:
        # Calculate the coefficient a using the formula: a = sum(x^n * y) / sum(x^(2n))
        if power is None:
            raise ValueError("Power must be provided if fixedPower is True")
        print(f"Power law here: {power}")
        coef = np.sum(x**power * y) / np.sum(x**(2 * power))
        if coefPositive and coef < 0:
            print("Coefficient is negative, setting to zero")
            coef = 0
    return (coef, power)

def fitPowerLawNew(x, y, params, func = 'powerLaw', diffBy = 'linear'):
    if func == 'powerLaw':
        # The parameters are c, n
        boundsToGive = ([-np.inf, -np.inf], np.inf)
    elif func == 'positiveCoefPowerLaw':
        boundsToGive = ([0, -np.inf], np.inf)
    # elif func == 'fixedPowerLaw':
    #     boundsToGive = ([ -np.inf], [np.inf]) #only c is variable
    #     params = [params[0]] #only c is variable
    # need to implement passing the fixed power using maybe **kwargs
    result = least_squares(residualsPowerLaw, x0 = params, bounds = boundsToGive, args = (x, y, func, diffBy), method='trf')
    return result.x, result.cost

def residualsPowerLaw(params, x, y, func = 'powerLaw', diffBy = 'linear'):
    if func == 'powerLaw':
        # The parameters are c, n
        fittingFunctionValues = power_law(x, *params)
    elif func == 'positiveCoefPowerLaw':
        # The parameters are c, n
        fittingFunctionValues = power_law(x, np.abs(params[0]), params[1])
    if diffBy == 'log': #use only with positiveCoefPowerLaw
        mask = y > 0
        x2 = x[mask]  # Remove problematic points to avoid division by zero or invalid operations involving log
        y2 = y[mask]
        fittingFunctionValues = power_law(x2, np.abs(params[0]), params[1])
        diff = np.log(fittingFunctionValues) - np.log(y2)
    else:
        diff = fittingFunctionValues - y #difference between y points and prediction
    return diff

### two power

def twoPowers(x, pows, c1, c2):
    return c1 * np.power(x, pows[0]) + c2 * np.power(x, pows[1])

def fitTwoPowers(x, y, params, func = 'fixCoef', diffBy = 'linear', pows = [1,3]):
    if func == 'fixCoef':
        # The parameters are c1, c2
        boundsToGive = ([-np.inf, -np.inf], [np.inf, np.inf])
    result = least_squares(residualsTwoPowers, x0 = params, bounds = boundsToGive, args = (x, y, func, diffBy, pows), method='trf')
    return result.x, result.cost

def residualsTwoPowers(params, x, y, func = 'powerLaw', diffBy = 'linear', pows = [1,3]):
    if func == 'fixCoef':
        # The parameters are c1, c2
        fittingFunctionValues = twoPowers(x, pows, *params)
    if diffBy == 'log': #use only with positiveCoefPowerLaw
        mask = y > 0
        x2 = x[mask]  # Remove problematic points to avoid division by zero or invalid operations involving log
        y2 = y[mask]
        fittingFunctionValues = twoPowers(x2, pows, *params)
        diff = np.log(fittingFunctionValues) - np.log(y2)
    else:
        diff = fittingFunctionValues - y #difference between y points and prediction
    return diff

### for spectral density fitting

def normalizedLorentzian(oms, om0, gamma):
    result = gamma**2 / ((om0 - oms)**2 + gamma**2)
    return result
def normalizedLorentzianGeneral(oms, om0, n, gamma):
    gamma = np.abs(gamma)  # Ensure gamma is non-negative
    return gamma**n / ((np.abs(om0 - oms)**n) + gamma**n)

def eqnNormalizedLorentzianGeneral(om0, n, gamma):
    return rf"$|\omega - {om0:.1e}|^{{{n:.2f}}} + |{gamma:.1e}|^{{{n:.2f}}}$"
def eqnNormalizedLorentzian(om0, gamma):
    return rf"$|\omega - {om0:.1e}|^2 + {gamma:.1e}^2$"

def fitDispersion(x, y, params, func = 'normalizedLorentzianGeneral', diffBy = 'log'):
    if func == 'normalizedLorentzian':
        boundsToGive = ([-np.inf, 0], np.inf)
    elif func == 'normalizedLorentzianGeneral':
        boundsToGive = ([-np.inf, 0, 0], [np.inf, 12, np.inf])
    result = least_squares(residualsForDispersion, x0 = params, bounds = boundsToGive, args=(x, y, func, diffBy), method='trf')
    return result.x, result.cost

def residualsForDispersion(params, x, y, func = 'normalizedLorentzianGeneral', diffBy = 'log'):
    if func == 'normalizedLorentzian':
        # The parameters are om0, gamma
        fittingFunctionValues = normalizedLorentzian(x, *params)
    elif func == 'normalizedLorentzianGeneral':
        # The parameters are om0, n, gamma
        fittingFunctionValues = normalizedLorentzianGeneral(x, *params)
    if diffBy == 'log':
        diff = np.log(fittingFunctionValues) - np.log(y)
    else:
        diff = fittingFunctionValues - y #difference between y points and prediction
    return diff