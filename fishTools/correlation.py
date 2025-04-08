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
    correlation = correlate(x, x, mode = 'full', method = 'fft')
    #normalizer = np.arange(n, 0, -1)  # Generates [n, n-1, ..., 1], this is required because of scipy's generated fft.
    normalizer = np.linspace(n, 1, num=n, endpoint=True) # Generates [n, n-1, ..., 1], this is required because of scipy's generated fft.
    return correlation[n-1:]/normalizer #Returns only non-negative lags.

def UnnormalizedTimeCorrelation(x):
    """
    Compute the time-correlation array <x*(t)x(t+T)> for a time series x.
    Uses scipy's correlation which does not divide by number of pairs used for correlation to normalize.

    Parameters:
        x (numpy.ndarray): The input time series.

    Returns:
        numpy.ndarray: The time-correlation array as a function of lag T.
    """
    n = len(x)
    x = x - np.mean(x)       # Demean the time series
    correlation = correlate(x, x, mode = 'full', method = 'fft')
    return correlation[n-1:]

def dispersionCalculation(corrs, samplingRate=1):
    """Here we are normalizing the dispersion by the sum of the absolute amplitudes of the FFT of the correlation.
    We could also normalize by the max which would give better peak detection."""
    #corrs should have shape qrange and tsequence
    tMax = corrs.shape[1] #ie the total number of iterations
    modeMax = corrs.shape[0]
    samplingRate = 1
    dispersion = np.zeros(corrs.T.shape)

    for i in range(modeMax):
        fftResult = np.fft.fft(corrs[i, :])
        absoluteAmplitudes = np.abs(np.fft.fftshift(fftResult))**2
        normalizer = np.sum(absoluteAmplitudes)
        dispersion[:,i] = absoluteAmplitudes/normalizer
    frequencies = np.fft.fftfreq(tMax, d=1/samplingRate)
    frequenciesSorted = np.fft.fftshift(frequencies) # Sort the FFT result to go from most negative to most positive frequency
    return (dispersion, frequenciesSorted)
