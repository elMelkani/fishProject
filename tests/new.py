#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate

from fishTools.fit import getFit, processParameters, singleExp, findNthZero2, findNthZero, singleExpFiniteWindow
from fishTools.correlation import timeCorrelation, UnnormalizedTimeCorrelation
from fishTools.plotting import plotParams, plotAutocorrelation

import timeit

def theory(timeSeries):
    temp =  sigma**2 * np.exp((1j*q - gamma)* timeSeries)/(2*gamma)
    return temp*(stopTime - tSequence)/dt

def theoryWindow(timeSeries):
    part1 = - sigma**2 * np.exp((1j*q - gamma)* timeSeries)/(4*gamma**2)
    part2 = sigma**2 * np.exp((1j*q + gamma)* timeSeries) *np.exp(-2*gamma*stopTime)/(4*gamma**2)
    theorySubtracted = (part1 + part2)
    return theory(timeSeries) + theorySubtracted/dt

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

# Parameters
dt = 0.01 # Time step
nSteps = 20*200
stopTime = nSteps*dt
tSequence = np.linspace(0, stopTime, nSteps, endpoint=False)

numRealizations = 800  # Number of independent runs for ensemble averaging

# Simulate stochastic differential equation
q = 0.6
gamma = 0.05
sigma = 0.4  # Noise strength
alpha = -gamma + 1j*q
#np.random.seed()

# Initialize arrays
xEnsemble = np.zeros((numRealizations, nSteps), dtype = 'complex64')
for j in range(numRealizations):
    x = np.zeros(nSteps, dtype = 'complex64')
    if j%10 == 0:
        print(j)
    for i in range(1, nSteps):
        noise = np.sqrt( 0.5 * dt) *sigma* (np.random.randn() + 1j*np.random.randn())
        x[i] = (1+dt*alpha)*x[i-1] + noise
    xEnsemble[j, :] = x

correlations = np.array([timeCorrelation(row) for row in xEnsemble])
correlation = np.mean(correlations, axis=0)  # (50,)
deviations = np.std(correlations.real, axis=0) + 1j*np.std(correlations.imag, axis=0)

whichZero = 10
#(complexExpFit, errorsFit, fittedTime, fitter, eqn) = getFit(tSequence, correlation, whichZero, 9000)
#complexExpFit = processParameters(complexExpFit.reshape([1,7]), "byAmplitude").reshape([7,1])
(complexExpFitSingle, errorsFitSingle, fittedTimeSingle, fitterSingle, eqnSingle) = getFit(tSequence, correlation, whichZero, 90, mode = 'singleExp')

(complexExpFit, errorsFit, fittedTime, fitter, eqn) = getFit(tSequence, correlation, whichZero, 90, mode = 'singleExpFiniteWindow')
# Plot results
fig, axs = plt.subplots(2, 1, figsize=(18, 12))

plotUntil = min(len(tSequence), int(10*fittedTime))
plotOptions = {
    "deviations": deviations[:plotUntil],
    "verticalLines": [
        (abs(2*np.pi/q), {"color": "k", "linestyle": ":"}),
        (abs(2*np.pi/complexExpFit[1]), {"color": "m", "linestyle": ":"}),
        #(abs(2*np.pi/complexExpFit[5]), {"color": "m", "linestyle": ":"}),
        (abs(2*np.pi/complexExpFitSingle[1]), {"color": "c", "linestyle": ":"}),
        (abs(1/gamma), {"color": "k", "linestyle": "--"}),
        (abs(1/complexExpFit[2]), {"color": "m", "linestyle": "--"}),
        #(abs(1/complexExpFit[6]), {"color": "m", "linestyle": "--"}),
        (abs(1/complexExpFitSingle[2]), {"color": "c", "linestyle": "--"})
        ]
     }
plotAutocorrelation(axs[0], tSequence[:plotUntil], correlation[:plotUntil], fittedTime, fitter[:plotUntil], 6000, **plotOptions)

axs[0].set_xlabel('Lag T')
axs[0].set_ylabel('Correlation')
axs[0].set_title(rf'Autocorrelation of Overdamped Oscillator Position fitted with {eqn}')

axs[0].plot(tSequence[:plotUntil], fitterSingle[:plotUntil].real, ":", label = 'Single exp fit real part')
axs[0].plot(tSequence[:plotUntil], fitterSingle[:plotUntil].imag, ":", label = 'Single exp fit imag part')


#axs[0].set_xlim([0, tSequence[plotUntil-1]])
axs[0].legend()





normalizer = np.linspace(nSteps, 1, num=nSteps, endpoint=True)

axs[1].plot(tSequence, correlation.real, label = 'Numerics real')
axs[1].plot(tSequence, correlation.imag, label = 'Numerics imag')
axs[1].plot(tSequence, theory(tSequence).real/normalizer, "--", label = 'Theory (inf) real')
axs[1].plot(tSequence, theory(tSequence).imag/normalizer, "--", label = 'Theory (inf) imag')
#axs[1].plot(tSequence, theoryWindowN(tSequence).real, "--", label = 'Theory (finite) real')
#axs[1].plot(tSequence, theoryWindowN(tSequence).imag, "--", label = 'Theory (finite) imag')
axs[1].plot(tSequence, theoryWindow(tSequence).real/normalizer, ":", label = 'Theory (finite) real')
axs[1].plot(tSequence, theoryWindow(tSequence).imag/normalizer, ":", label = 'Theory (finite) imag')
minLimit = min(np.concatenate((correlation.real, correlation.imag)))
maxLimit = max(np.concatenate((correlation.real, correlation.imag)))
axs[1].set_ylim([minLimit, maxLimit])
axs[1].legend()



"""
colors = plt.cm.viridis(np.linspace(0, 1, numRealizations))
axis = axs[1]
for i, h in enumerate(xEnsemble):
    axis.plot(tSequence, h.real, color=colors[i], alpha =.3, linestyle='-')
    axis.plot(tSequence, h.imag, color=colors[i], alpha =.3, linestyle=':')
"""
plt.tight_layout()
plt.show()
"""
q = 0.6
gamma = 0.05
A = sigma**2/(2*gamma)

zeroAt = int(nSteps/2)

y = singleExpFiniteWindow(tSequence[:zeroAt], (nSteps, zeroAt, 1), A, q, gamma)
plt.plot(tSequence[:zeroAt], y.real, "-", label = 'Fitter real')
plt.plot(tSequence[:zeroAt], y.imag, "-", label = 'Fitter imag')
y = singleExp(tSequence, A, q, gamma)
plt.plot(tSequence, y.real, "-", label = 'Fitter exp real')
plt.plot(tSequence, y.imag, "-", label = 'Fitter exp imag')
plt.plot(tSequence, theoryWindowN(tSequence).real, "--", label = 'Theory (finite) real')
plt.plot(tSequence, theoryWindowN(tSequence).imag, "--", label = 'Theory (finite) imag')
plt.plot(tSequence, theoryWindow(tSequence).real/normalizer, ":", label = 'Theory finite real')
plt.plot(tSequence, theoryWindow(tSequence).imag/normalizer, ":", label = 'Theory finite imag')
plt.legend()
"""
# #Testing non-normalized stuff:
# correlations = np.array([UnnormalizedTimeCorrelation(row) for row in xEnsemble])
# correlation = np.mean(correlations, axis=0)  # (50,)
# plt.plot(tSequence, correlation.real, label = 'Numerics real')
# plt.plot(tSequence, correlation.imag, label = 'Numerics imag')
# plt.plot(tSequence, theory(tSequence).real, ":", label = 'Theory (inf) real')
# plt.plot(tSequence, theory(tSequence).imag, ":", label = 'Theory (inf) imag')
# plt.plot(tSequence, theoryWindow(tSequence).real, "--", label = 'Theory (finite) real')
# plt.plot(tSequence, theoryWindow(tSequence).imag, "--", label = 'Theory (finite) imag')
# minLimit = min(np.concatenate((correlation.real, correlation.imag)))
# maxLimit = max(np.concatenate((correlation.real, correlation.imag)))
# #axs[1].set_ylim([minLimit, maxLimit])
# plt.legend()
