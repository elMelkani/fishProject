#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from scipy.signal import correlate
import numpy as np
from scipy.interpolate import interp1d

def timeCorrelation(x):
    """
    Compute the time-correlation array <x*(t)x(t+T)> for a time series x.
    Uses scipy's correlation which does not divide by number of pairs used for correlation to normalize --- so we do this ourselves.

    Parameters:
        x (numpy.ndarray): The input time series.
    Returns:
        numpy.ndarray: The time-correlation array as a function of lag T. Returns only non-negative part since negative part is just the complex conjugate.
    """
    n = len(x)
    x = x - np.mean(x)       # Demean the time series
    correlation = correlate(x, x, mode = 'full', method = 'fft') # computes z[l] = sum_l x[l] x*[l-k]
    #When computing correlation for h we want h* to be ahead of h to see positive modes. See latex notes.
    normalizer = np.linspace(n, 1, num=n, endpoint=True) # Generates [n, n-1, ..., 1], this is required because of scipy's generated fft.
    return correlation[n-1:]/normalizer #Returns only non-negative lags.

# def unnormalizedTimeCorrelation(x):
#     """
#     Compute the time-correlation array <x*(t)x(t+T)> for a time series x.
#     Uses scipy's correlation which does not divide by number of pairs used for correlation to normalize.

#     Parameters:
#         x (numpy.ndarray): The input time series.

#     Returns:
#         numpy.ndarray: The time-correlation array as a function of lag T.
#     """
#     n = len(x)
#     x = x - np.mean(x)       # Demean the time series
#     correlation = correlate(x, x, mode = 'full', method = 'fft')
#     return correlation[n-1:]

def dispersionCalculation(corrs, samplingRate = 1, normalizeBy = None, fractionToTake = 1):
    """
    Sampling rate is 1 for simulations and 60 (60 frames per second) for videos.
    normalizeBy: 'area' normalizes the dispersion by the sum of the absolute amplitudes of the FFT of the correlation.
        'max' gives better peak detection.
    fractionToTake: if 0.5, takes up to half of the correlation array. The rest has more noise.
    """
    #corrs should have shape qrange and tsequence
    tMax = corrs.shape[1] #ie the total number of iterations
    modeMax = corrs.shape[0]
    toTake = int(tMax * fractionToTake) # number of points to take from the correlation array
    dispersion = np.zeros((toTake, modeMax)) # shape (tMax, modeMax)

    for q in range(modeMax):
        fftResult = np.fft.fft(corrs[q, :][:toTake])
        absoluteAmplitudes = np.abs(np.fft.fftshift(fftResult))**2
        if normalizeBy is None:
            normalizer = 1
        elif normalizeBy == 'area':
            normalizer = np.sum(absoluteAmplitudes)
        elif normalizeBy == 'max':
            normalizer = np.max(absoluteAmplitudes)
        dispersion[:,q] = absoluteAmplitudes/normalizer
    frequencies = np.fft.fftfreq(toTake, d=1/samplingRate) #send total time and dt here.
    frequenciesSorted = np.fft.fftshift(frequencies) # Sort the FFT result to go from most negative to most positive frequency
    return (dispersion, frequenciesSorted)

def getCommonInterpolation(xs, ys, numPoints = 500, interpolationType = 'linear'):
    """
    xs: list of x arrays of different lengths sampled at different times
    ys: list of y arrays of corresponding values
    numPoints: number of points to interpolate to
    """
    xMin = max(xn.min() for xn in xs)# avoid extrapolation
    xMax = min(xn.max() for xn in xs)
    xCommon = np.linspace(xMin, xMax, numPoints)
    y_interp_list = []
    for xn, yn in zip(xs, ys):
        interp_fn = interp1d(xn, yn, kind = interpolationType, bounds_error=False, fill_value = np.nan)
        y_interp = interp_fn(xCommon) # interpolates this pair of x and y into the common x
        y_interp_list.append(y_interp)
    Y = np.vstack(y_interp_list)  # shape: (num_curves, num_points)
    return xCommon, Y

#TODO: Test this function
def combineData(correlations):
    """
    Input: Correlations is a list of nRealizations number of np arrays of shape (nModes, iters) where iters is different for each realization.
    nRealizations here maybe reduced if some runs were too short.
    Combine arrays of different lengths by calculating the mean and standard deviation for each index across all arrays.
    """
    maxCols = max(arr.shape[1] for arr in correlations)
    means = []
    stds = []

    for col in range(maxCols):
        # Collect slices from all arrays that have this column
        colValues = np.array([arr[:, col] for arr in correlations if arr.shape[1] > col])

        # Compute mean and std along axis=0 (across arrays)
        meanCol = np.mean(colValues, axis=0)
        stdColReal = np.std(colValues.real, axis=0, ddof=1 if colValues.shape[0] > 1 else 0)
        stdColImag = np.std(colValues.imag, axis=0, ddof=1 if colValues.shape[0] > 1 else 0)
        # we use ddof=1 for sample std deviation, but if only one realization, we set it to 0

        means.append(meanCol)
        stds.append(stdColReal + 1j*stdColImag)  # Combine real and imaginary stds. In this way of calculating std we are taking real and imag parts to be independent.
    
    meanCorrelationPerQ = np.stack(means, axis=1) #shape = (nModes, maxCols)
    deviationPerQ = np.stack(stds, axis=1) #shape = (nModes, maxCols)
    return meanCorrelationPerQ, deviationPerQ