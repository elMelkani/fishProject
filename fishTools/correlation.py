#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from scipy.signal import correlate
import numpy as np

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

def dispersionCalculation(corrs, samplingRate = 1):
    """Here we are normalizing the dispersion by the sum of the absolute amplitudes of the FFT of the correlation.
    We could also normalize by the max which would give better peak detection."""
    #corrs should have shape qrange and tsequence
    tMax = corrs.shape[1] #ie the total number of iterations
    modeMax = corrs.shape[0]
    dispersion = np.zeros(corrs.T.shape)

    for i in range(modeMax):
        fftResult = np.fft.fft(corrs[i, :])
        absoluteAmplitudes = np.abs(np.fft.fftshift(fftResult))**2
        normalizer = np.sum(absoluteAmplitudes)
        dispersion[:,i] = absoluteAmplitudes/normalizer
    frequencies = np.fft.fftfreq(tMax, d=1/samplingRate)
    frequenciesSorted = np.fft.fftshift(frequencies) # Sort the FFT result to go from most negative to most positive frequency
    return (dispersion, frequenciesSorted)

#TODO: Test this function
def combineData(correlations):
    """
    Input: Correlations is a list of nRealizations number of np arrays of shape (nModes, iters) where iters is different for each realization.
    nRealizations here maybe reduced if some runs were too short.
    Combine arrays of different lengths by calculating the mean and standard deviation for each index across all arrays.
    """
    #TODO: Move to fishtools. Make test file to plot to check if it works well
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