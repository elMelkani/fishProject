#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
from scipy.interpolate import interp1d
import scipy.signal as ssig
import scipy.fft as sfft

### Helper functions: 

def bestOverlapFraction(nSegments, n, overlapFraction):
    """ 
    Given nSegments, n, and a desired overlapFraction, finds the best possible overlapFraction that can be achieved by integer nperseg and step.
    The essential theory is in the definition of divideForWelch.
    """

    # Compute segment length and step from the given overlap fraction and desired number of segments
    denom = nSegments - (nSegments - 1) * overlapFraction
    nperseg = int(np.floor(n / denom))
    step = int(np.floor(n * (1 - overlapFraction)/denom))
    #use floor to underestimate nperseg and step to avoid exceeding the length of x

    return step, n - step * (nSegments - 1) # adjusts nperseg slightly if equation not exactly satisfied

    total_covered = step * (nSegments - 1) + nperseg

    if total_covered == n:
        return step, nperseg 
    if total_covered < n: #
        return step, n - step * (nSegments - 1) # increase nperseg to cover the whole signal 
    if total_covered > n: #should not happen because of underestimation earlier
        return step, n - step * (nSegments - 1) # increase nperseg to cover the whole signal 

def divideForWelch(x, nSegments = None, nperseg = None, overlapFraction = 0.5, window = 'hann'):
    """ 
    Finds parameters to divide the input signal into segments for Welch's method.

    Parameters:
        nSegments: The number of segments to divide the signal into. If this is None, the function will check value of nperseg.
        nperseg: The length of each segment. If this is also None, it will use nSegments = 4.
        overlapFraction: The fraction of overlap between segments (0 ≤ overlapFraction < 1).
        window: The window function to apply to each segment ('hann' or None for no window). Use hann to correct for edge effects.

    The essential theory is:
        (nSegments - 1) * step + nperseg = n
        step = (1 - overlapFraction) * nperseg
    such that given any one of nperseg or nSegments, gives the other as well as step
    """
    n = len(x)
    if nSegments is None and nperseg is None:
        nSegments = 4  # Default number of segments if nothing is provided
    if nSegments is not None:
        step, nperseg = bestOverlapFraction(nSegments, n, overlapFraction)
    elif nperseg is not None: # If nperseg is provided, calculate step based on overlapFraction
        # if nperseg < n:
        step = int(np.floor(nperseg * (1 - overlapFraction)))
            

    if window == 'hann':
        win = ssig.windows.hann(nperseg)
    elif window is None or window == 'ones':
        win = np.ones(nperseg)
    else:
        raise ValueError("Only 'hann' and None are supported for now.")
    # Note: window is not normalized here since we do not care about its energy contribution as long as it is equal for all segments.
    return step, nperseg, win

def getSegmentsForWelch(x, nSegments = None, nperseg = None, overlapFraction = 0.5, window = 'hann'):
    """ 
    Divides the input signal into segments for Welch's method.

    Parameters:
        nSegments: The number of segments to divide the signal into. If this is None, the function will check value of nperseg.
        nperseg: The length of each segment. If this is also None, it will use nSegments = 4.
        overlapFraction: The fraction of overlap between segments (0 ≤ overlapFraction < 1).
        window: The window function to apply to each segment ('hann' or None for no window). Use hann to correct for edge effects.
    """
    step, nperseg, win = divideForWelch(x, nSegments, nperseg, overlapFraction, window)

    segments = []
    i = 0
    continueLooping = True
    while continueLooping:
        start = i * step
        # if start + nperseg > len(x): # even when the total length is not covered perfectly, this computed value should only be less than the length of x 
        #     break
        seg = x[start:start + nperseg]
        if start + nperseg >= len(x): # last segment
            continueLooping = False
            if len(seg) < nperseg:
                if nSegments is not None:
                    # Shouldn't happen if everything is aligned
                    print(f"Warning: Segment {i} is shorter than nperseg = {nperseg}. Length: {len(seg)}")
                    print(f"Step {step}, len(x) {len(x)}, nperseg {nperseg}, len(win) {len(win)}.")
                if len(seg) < nperseg//4: # if less than a quarter of the segment length
                    if i > 0: # if not the first segment of this signal, we discard.
                        print(f"Warning: Segment {i} is of length {len(seg)} while nperseg = {nperseg}. Segment discarded.")
                        break
                    else: # if the first segment, we don't discard it so that we at least have one segment to work with.
                        print(f"Warning: Segment {i} is of length {len(seg)} while nperseg = {nperseg}. Segment will be padded.")
                seg = np.ravel(seg)          # make sure seg is 1-D before padding
                seg = np.pad(seg, (0, nperseg - len(seg)))
            
        seg = seg.flatten() * win.flatten()
        segments.append(seg)
        i += 1
    if len(segments) == 0:
        raise ValueError("No segments could be made.")
    return segments

def getSegmentsForWelchFromManySignals(lis, nperseg, overlapFraction = 0.5, window = 'hann'):
    """ 
    Divides a list of input signals into segments of length nperseg (with possible modifications) for Welch's method.
    """
    maxLen = max(len(x) for x in lis)
    # minLen = min(len(x) for x in lis)
    if nperseg > maxLen:
        print(f"Warning: nperseg {nperseg} is greater than the maximum length of input signals. Setting nperseg to {maxLen//2}.")
        nperseg = maxLen//2

    allSegs = []
    for x in lis:
        segments = getSegmentsForWelch(x, nSegments = None, nperseg = nperseg, overlapFraction = overlapFraction, window = window)
        allSegs.extend(segments)

    return allSegs

### Time correlation functions:

def timeCorrelationWelchSegments(segments):
    """
    Estimate the time-correlation of a signal using Welch-like segment averaging on segments of the signal.
    Returns:
        R_mean : mean autocorrelation
        R_std  : standard deviation of autocorrelation across segments
    """

    outputs = []
    for seg in segments:
        acf = timeCorrelation(seg)
        if acf[0] != 0:
            acf /= acf[0]  # Normalize #removed because sometimes illegal value due to too much padding i think.
            outputs.append(acf)
        else:
            print("Warning: Zero lag value of autocorrelation is zero (probably a segment of all zeros), skipping this segment.")
            # print(seg)

    outputs = np.array(outputs)
    mean = np.mean(outputs, axis=0)
    stdReal = np.std(outputs.real, axis=0)
    stdImag = np.std(outputs.imag, axis=0)

    return mean, stdReal + 1j * stdImag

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
    correlation = ssig.correlate(x, x, mode = 'full', method = 'fft') # computes z[l] = sum_l x[l] x*[l-k]
    #When computing correlation for h we want h* to be ahead of h to see positive modes. See latex notes.
    normalizer = np.linspace(n, 1, num=n, endpoint=True) # Generates [n, n-1, ..., 1], this is required because of scipy's generated fft.
    return correlation[n-1:]/normalizer #Returns only non-negative lags.

def timeCorrelationWelch(x, nSegments = 8, nperseg = None, overlapFraction = 0.5, window='hann'):
    segments = getSegmentsForWelch(x, nSegments, nperseg, overlapFraction, window)
    mean, std = timeCorrelationWelchSegments(segments)
    return mean

### Spectral density functions:

def dispersionWelchSegments(segments, samplingRate = 1, normalizeBy = None):
    """
    Estimate the spectral density of a signal using Welch-like segment averaging on segments of the signal.
    Returns:
        P_mean : mean spectral density
        P_std  : standard deviation of spectral density across segments
    """
    outputs = []
    if segments is None or len(segments) == 0:
        raise ValueError("No segments provided for dispersion calculation.")
    for seg in segments:
        fftSeg = sfft.fft(seg)
        power = np.abs(fftSeg)**2

        norm_factor = np.sum(np.abs(seg)**2) # Normalize by power at lag zero (i.e., segment energy)
        power /= norm_factor  # <- per-segment normalization
        outputs.append(power)

    outputs = np.array(outputs)
    P_avg = np.mean(outputs, axis=0)
    P_avg_shifted = sfft.fftshift(P_avg)
    P_avg_shifted_normalized = normalizeDispersion(P_avg_shifted, normalizeBy)

    P_std = np.std(outputs.real, axis=0)
    P_std_shifted = sfft.fftshift(P_std)

    nperseg = len(segments[0])  # Assuming all segments have the same length
    f_shifted = sfft.fftshift(sfft.fftfreq(nperseg, d=1/samplingRate))

    return P_avg_shifted_normalized, P_std_shifted, f_shifted

def normalizeDispersion(dispersion, normalizeBy = None):
    if normalizeBy is None:
        normalizer = 1
    elif normalizeBy == 'area':
        normalizer = np.sum(dispersion)
    elif normalizeBy == 'max':
        normalizer = np.max(dispersion)
    return dispersion/normalizer  # Normalize the average power spectrum

def normalizedDispersionWelch_core(x, samplingRate = 1, nSegments = 8, nperseg = None, overlapFraction = 0.5, window='hann', normalizeBy = None):
    """
    Estimate the spectral density of a signal using Welch-like segment averaging.
    We shall be normalizing the spectral density of each segment before averaging.
    """
    segments = getSegmentsForWelch(x, nSegments, nperseg, overlapFraction, window)

    outputs = []

    # normFactors = []
    for seg in segments:
        fftSeg = sfft.fft(seg)
        power = np.abs(fftSeg)**2

        norm_factor = np.sum(np.abs(seg)**2) # Normalize by power at lag zero (i.e., segment energy)
        # normFactors.append(norm_factor)
        if normalizeBy is not None:
            power /= norm_factor  # <- per-segment normalization
        outputs.append(power)

    outputs = np.array(outputs)
    P_avg = np.mean(outputs, axis=0)
    P_avg_shifted = sfft.fftshift(P_avg)
    P_avg_shifted_normalized = normalizeDispersion(P_avg_shifted, normalizeBy)

    # if normalizeBy is None: # the normalizeDispersion function does nothing in this case, so we reverse the normalization here.
    #     averageNormFactor = np.mean(normFactors)
    #     P_avg_shifted_normalized *= averageNormFactor

    P_std = np.std(outputs.real, axis=0)
    P_std_shifted = sfft.fftshift(P_std)

    f_shifted = sfft.fftshift(sfft.fftfreq(len(P_avg), d=1/samplingRate))
    return P_avg_shifted_normalized, P_std_shifted, f_shifted

def normalizedDispersionWelch(x, samplingRate = 1, nSegments = 8, nperseg = None, overlapFraction = 0.5, window='hann', normalizeBy = None):
    """
    Estimate the spectral density of a signal using Welch-like segment averaging.
    We shall be normalizing the spectral density of each segment before averaging.
    """
    P_avg_shifted_normalized, _, f_shifted = normalizedDispersionWelch_core(x, samplingRate, nSegments, nperseg, overlapFraction, window, normalizeBy)
    return P_avg_shifted_normalized, f_shifted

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
        dispersion[:,q] = normalizeDispersion(absoluteAmplitudes, normalizeBy)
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
        f, Pxx = ssig.welch(signal,
            fs = samplingRate,                  # Sampling frequency
            window ='hann',           # Window function
            nperseg = nperseg, # Segment length; Increase for higher frequency resolution, noisier estimate. Recommend ≈ N/8 to N/4
            noverlap = noverlap, # Overlap between segments; Increase for smoother PSD, more averaging
            return_onesided=False,    # For complex signals (use True for real)
            scaling='spectrum' # Scale the PSD by the number of points in each segment
        )
        if counter == 0: # only do this calculation once since it gives same result each time
            idx_sorted = np.argsort(f)
            counter += 1
        dispersion[:,q] = normalizeDispersion(Pxx[idx_sorted].T, normalizeBy)
    return (dispersion, f[idx_sorted])

### Other:

def getCommonInterpolation(xs, ys, numPoints = 500, interpolationType = 'linear', minSeries = -1):
    """
    xs: list of x arrays of different lengths sampled at different times
    ys: list of y arrays of corresponding values
    numPoints: number of points to interpolate to
    interpolationType: passed to scipy.interpolate.interp1d
    minSeries: decides range of interpolation based on whether there are at least minSeries number of overlapping series in that range
    """
    if minSeries == -1: # Restrict to where all data series overlap
        xMin = max(xn.min() for xn in xs)
        xMax = min(xn.max() for xn in xs)
    else: # Use full extent but will delete the edges later
        xMin = min(xn.min() for xn in xs)
        xMax = max(xn.max() for xn in xs)
    xCommon = np.linspace(xMin, xMax, numPoints)
    y_interp_list = []
    for xn, yn in zip(xs, ys):
        interp_fn = interp1d(xn, yn, kind = interpolationType, bounds_error=False, fill_value = np.nan)
        y_interp = interp_fn(xCommon) # interpolates this pair of x and y into the common x
        y_interp_list.append(y_interp)
    Y = np.vstack(y_interp_list)  # shape: (num_curves, num_points)

    if not minSeries == -1: # Keep only columns with at least minSeries non-nan values
        valid_mask = np.sum(~np.isnan(Y), axis=0) >= minSeries
        xCommon = xCommon[valid_mask]
        Y = Y[:, valid_mask]
    
    return xCommon, Y

def combineData(correlations):
    """
    Input: Correlations is a list of nRealizations number of np arrays of shape (nModes, iters) where iters is different for each realization.
    Combines arrays of different lengths by calculating the mean and standard deviation for each index across all arrays.
    """
    maxCols = max(arr.shape[1] for arr in correlations) #ie max time
    means = []
    stds = []
    amps = np.array([arr[:, 0] for arr in correlations]) #first value for each q and each correlation array; amps has shape (nRealizations, nModes)
    meanAmps = np.mean(amps, axis = 0)

    for col in range(maxCols):
        # Collect slices from all arrays that have this column
        colValues = np.array([arr[:, col]/amps[j] for j, arr in enumerate(correlations) if arr.shape[1] > col]) #Normalize each column by the first value (amplitude) of that column

        # Compute mean and std along axis=0 (across arrays)
        meanCol = np.mean(colValues, axis=0)
        stdColReal = np.std(colValues.real, axis=0, ddof=1 if colValues.shape[0] > 1 else 0)
        stdColImag = np.std(colValues.imag, axis=0, ddof=1 if colValues.shape[0] > 1 else 0)
        # we use ddof=1 for sample std deviation, but if only one realization, we set it to 0

        means.append(meanCol)
        stds.append(stdColReal + 1j*stdColImag)  # Combine real and imaginary stds. In this way of calculating std we are taking real and imag parts to be independent.
    
    meanCorrelationPerQ = np.stack(means, axis=1) #shape = (nModes, maxCols)
    deviationPerQ = np.stack(stds, axis=1) #shape = (nModes, maxCols)
    return meanCorrelationPerQ*meanAmps[:, None], deviationPerQ*meanAmps[:, None] #multiply by mean amplitudes to get the right scale for the correlations
