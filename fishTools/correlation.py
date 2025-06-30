#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from scipy.signal import correlate, welch
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal.windows import hann
from scipy.fft import fft, fftfreq, fftshift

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

def divideForWelch(x, nSegments = 8, overlapFraction = 0.5, window = 'hann'):
    n = len(x)
    # Compute segment length and step from overlap fraction and desired number of segments
    denom = nSegments - (nSegments - 1) * overlapFraction
    nperseg = int(np.floor(n / denom))
    step = int(np.floor(n * (1 - overlapFraction)/denom))
    #use floor to underestimate nperseg and step to avoid exceeding the length of x

    # Adjust if rounding caused mismatch
    total_covered = step * (nSegments - 1) + nperseg
    if total_covered > n: #should not happen
        print('Time correlation warning: Total larger')
        nperseg -= (total_covered - n)
        step = int(np.floor(nperseg * (1 - overlapFraction)))

    if window == 'hann':
        win = hann(nperseg)
    elif window is None or window == 'ones':
        win = np.ones(nperseg)
    else:
        raise ValueError("Only 'hann' and None are supported for now.")
    return step, nperseg, win


def timeCorrelationWelch(x, nSegments = 8, overlapFraction = 0.5, window='hann'):
    """
    Estimate the autocorrelation of a signal using Welch-like segment averaging.

    Parameters:
        x              : 1D array (complex or real) signal
        nSegments      : number of segments to divide the signal into
        overlapFraction: fractional overlap between segments (0 ≤ overlap < 1)
        window         : window function ('hann' or None)
    
    Returns:
        R_mean : mean autocorrelation
        R_std  : standard deviation of autocorrelation across segments
    """
    step, nperseg, win = divideForWelch(x, nSegments, overlapFraction, window)

    segments = []
    for i in range(nSegments):
        start = i * step
        seg = x[start:start + nperseg]
        if len(seg) < nperseg:
            # Shouldn't happen if everything is aligned
            print(f"Warning: Segment {i} is shorter than nperseg. Length: {len(seg)}")
            seg = np.pad(seg, (0, nperseg - len(seg)))
        seg = seg.flatten() * win.flatten()
        acf = timeCorrelation(seg)
        acf /= acf[0]  # Normalize
        segments.append(acf)

    segments = np.array(segments)
    mean = np.mean(segments, axis=0)
    stdReal = np.std(segments.real, axis=0)
    stdImag = np.std(segments.imag, axis=0)

    return mean, stdReal + 1j * stdImag

def normalizedDispersionWelch(x, samplingRate = 1, nSegments = 8, overlapFraction = 0.5, window='hann', normalizeBy = None):
    """
    Estimate the spectral density of a signal using Welch-like segment averaging.
    We shall be normalizing the spectral density of each segment before averaging.

    Parameters:
        x              : 1D array (complex or real) signal
        nSegments      : number of segments to divide the signal into
        overlapFraction: fractional overlap between segments (0 ≤ overlap < 1)
        window         : window function ('hann' or None)
    
    Returns:
        R_mean : mean autocorrelation
        R_std  : standard deviation of autocorrelation across segments
    """
    step, nperseg, win = divideForWelch(x, nSegments, overlapFraction, window)

    segments = []
    for i in range(nSegments):
        start = i * step
        seg = x[start:start + nperseg]
        if len(seg) < nperseg:
            # Shouldn't happen if everything is aligned
            print(f"Warning: Segment {i} is shorter than nperseg. Length: {len(seg)}")
            seg = np.pad(seg, (0, nperseg - len(seg)))
        seg = seg.flatten() * win.flatten()
        fft_seg = fft(seg)
        power = np.abs(fft_seg)**2

        norm_factor = np.sum(np.abs(seg)**2) # Normalize by power at lag zero (i.e., segment energy)
        power /= norm_factor  # <- per-segment normalization
        segments.append(power)

    segments = np.array(segments)
    P_avg = np.mean(segments, axis=0)
    P_avg_shifted = fftshift(P_avg)
    if normalizeBy is None:
        normalizer = 1
    elif normalizeBy == 'area':
        normalizer = np.sum(P_avg_shifted)
    elif normalizeBy == 'max':
        normalizer = np.max(P_avg_shifted)
    P_avg_shifted /= normalizer  # Normalize the average power spectrum
    f_shifted = fftshift(fftfreq(nperseg, d=1/samplingRate))
    return P_avg_shifted, f_shifted


# def timeCorrelationWelch(x, nperseg = None, noverlap = None, window = 'hann'):
#     """
#     Estimate the autocorrelation of a signal using Welch-like segment averaging.

#     Parameters:
#         x         : 1D array (complex or real) signal
#         nperseg   : segment length
#         noverlap  : number of overlapping points between segments
#         window    : window function (e.g., 'hann' or None)
#     """
#     n = len(x)
#     if nperseg is None or nperseg > n:
#         nperseg = n // 8
#     if noverlap is None:
#         noverlap = nperseg // 2
#     step = nperseg - noverlap

#     if window == 'hann':
#         win = hann(nperseg)
#     elif window is None:
#         win = np.ones(nperseg)
#     else:
#         raise ValueError("Only 'hann' and None are supported for now.")

#     win = win / np.sqrt(np.sum(win**2))  # Normalize for energy

#     segments = []
#     for start in range(0, n - nperseg + 1, step):
#         seg = x[start:start+nperseg] * win
#         acf_full = timeCorrelation(seg)
#         segments.append(acf_full/acf_full[0])  # Normalize by the first value (which is the variance of the segment)

#     segments = np.array(segments)
#     R_mean = np.mean(segments, axis=0)
#     std_real  = np.std(segments.real, axis=0)
#     std_imag  = np.std(segments.imag, axis=0)
#     # pp = R_mean[0].real

#     return R_mean, (std_real + 1j* std_imag)

def dispersionCalculation(corrs, samplingRate = 1, normalizeBy = None, fractionToTake = 1):
    """
    Sampling rate is 1 for simulations and 60 (60 frames per second) for videos.
    normalizeBy -> 
        'area': normalizes the dispersion by the sum of the absolute amplitudes of the FFT of the correlation.
        'max' : gives better peak detection.
    fractionToTake: if 0.5, takes up to half of the correlation array. The rest has more noise.
    """
    tMax = corrs.shape[1]
    modeMax = corrs.shape[0]
    toTake = int(tMax * fractionToTake) # number of points to take from the correlation array
    dispersion = np.zeros((toTake, modeMax)) # shape (tMax, modeMax)

    for q in range(modeMax):
        fftResult = np.fft.fft(corrs[q, :][:toTake])
        # absoluteAmplitudes = np.abs(np.fft.fftshift(fftResult))**2 #TODO: why?
        absoluteAmplitudes = np.abs(np.fft.fftshift(fftResult))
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

def dispersionCalculationWelch(deltaQs, samplingRate = 1, normalizeBy = None, segment = 8, overlapFraction = 0.5):
    tMax = deltaQs.shape[0] #ie the total number of iterations
    modeMax = deltaQs.shape[1]
    
    nperseg = tMax//segment
    noverlap = int(tMax*overlapFraction/segment)
    dispersion = np.zeros((nperseg, modeMax)) # shape (tMax, modeMax)
    counter = 0
    for q in range(modeMax):
        signal = np.conj(deltaQs[:, q])
        f, Pxx = welch(signal,
            fs = samplingRate,                  # Sampling frequency
            window ='hann',           # Window function
            nperseg = nperseg, # Segment length; Increase for higher frequency resolution, noisier estimate. Recommend ≈ N/8 to N/4
            noverlap = noverlap, # Overlap between segments; Increase for smoother PSD, more averaging
            return_onesided=False,    # For complex signals (use True for real)
            scaling='spectrum' # Scale the PSD by the number of points in each segment
        )
        if normalizeBy is None:
            normalizer = 1
        elif normalizeBy == 'area':
            normalizer = np.sum(Pxx)
        elif normalizeBy == 'max':
            normalizer = np.max(Pxx)
        if counter == 0:
            idx_sorted = np.argsort(f)
            counter += 1
        dispersion[:,q] = Pxx[idx_sorted].T/normalizer
    return (dispersion, f[idx_sorted])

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
    Combines arrays of different lengths by calculating the mean and standard deviation for each index across all arrays.
    """
    maxCols = max(arr.shape[1] for arr in correlations) #ie max time
    means = []
    stds = []
    amps = np.array([arr[:, 0] for arr in correlations]) #first value for each q and each correlation array
    meanAmps = np.mean(amps, axis = 0)

    for col in range(maxCols):
        # Collect slices from all arrays that have this column
        colValues = np.array([arr[:, col]/amps for arr in correlations if arr.shape[1] > col])

        # Compute mean and std along axis=0 (across arrays)
        meanCol = np.mean(meanAmps*colValues, axis=0)
        stdColReal = np.std(colValues.real, axis=0, ddof=1 if colValues.shape[0] > 1 else 0)
        stdColImag = np.std(colValues.imag, axis=0, ddof=1 if colValues.shape[0] > 1 else 0)
        # we use ddof=1 for sample std deviation, but if only one realization, we set it to 0

        means.append(meanCol)
        stds.append(stdColReal + 1j*stdColImag)  # Combine real and imaginary stds. In this way of calculating std we are taking real and imag parts to be independent.
    
    meanCorrelationPerQ = np.stack(means, axis=1) #shape = (nModes, maxCols)
    deviationPerQ = np.stack(stds, axis=1) #shape = (nModes, maxCols)
    return meanCorrelationPerQ, deviationPerQ
