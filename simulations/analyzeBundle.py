import os
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d

import init_phycalc
from analysisClass import shapeAnalysis
from fishTools.fileManagement import createFolder, REPO_PATH, loadDictFromCSV
from fishTools.correlation import combineData, dispersionCalculation
from fishTools.fitting import fitPowerLaw

newF = 'may14'
badSeeds = [7,9,11]
seeds = range(12)
runFolder = os.path.join(REPO_PATH, f"simulations/saves/{newF}/")
fileNamePrefix = ""
params = loadDictFromCSV(f"{runFolder}{fileNamePrefix}params.csv")
whichZero = 6

nEntries = len(seeds) - len(badSeeds)
cmap = plt.get_cmap('hsv')  #'hsv', 'rainbow', 'nipy_spectral', 'plasma', etc.
colors = [cmap(i / nEntries) for i in range(nEntries)]  # sample evenly across the colormap

dicts = []
lengths = []
labels = []
allCorrelations = []
radii = []
for seed in seeds:
    path = f"{runFolder}run{seed}/{fileNamePrefix}"
    dict = np.load(f'{path}zero{whichZero}_analysis.npy', allow_pickle=True).item()
    dicts.append(dict)
    corr = dict['correlations']
    allCorrelations.append(corr)
    lengths.append(len(corr[0]))
    label =f'S{seed} [{lengths[seed]}]'
    labels.append(label)
    radii.append(dict['meanRadius'])
    print(f"Loaded data from run {seed}")

path = f"{runFolder}total/"
createFolder(path) #makes folder only if it does not already exist

correlationsToUse = []
for seed in seeds:
    if seed in badSeeds:
        continue
    corr = dicts[seed]['correlations']
    correlationsToUse.append(corr)

mean, dev = combineData(correlationsToUse) #both are shape = (nModes, maxIters)
modeMax = mean.shape[0]
qArray = np.arange(2, modeMax, dtype=float)
meanRadius = np.mean(radii)

#Power plot:
fig, ax = plt.subplots(constrained_layout=True, figsize=(6, 6))
fig.suptitle(f"Power function $C_n(0) = \\langle \\Delta_n(\\tau)\\Delta^*_n(\\tau) \\rangle_\\tau$ for run {newF}")

c = 0
for seed in seeds:
    if seed in badSeeds:
        continue
    amps = allCorrelations[seed][2:,0]
    ax.loglog(qArray, amps.real, color=colors[c], label = labels[seed], alpha = 0.5)
    c += 1
ax.plot(qArray, mean[2:,0].real, label = 'Mean ±1 Std Dev', color='black')
ax.fill_between(qArray, (mean - dev)[2:,0].real,  (mean + dev)[2:,0].real, color='black', alpha=0.3)

amps = mean[2:,0].real
coef1, power1 = fitPowerLaw(qArray[10:modeMax // 4], amps[10:modeMax // 4])
coef2, power2 = fitPowerLaw(qArray[2*modeMax // 3:-1], amps[2*modeMax // 3:-1])

ax.loglog(qArray, coef1 * qArray**(power1), label = rf"{coef1:.2e}$q^{{{power1:.2f}}}$", linestyle='--', color='r')
ax.loglog(qArray, coef2 * qArray**(power2), label = rf"{coef2:.2e}$q^{{{power2:.2f}}}$", linestyle='--', color='g')

ax.legend()
ax.set_ylabel("$C_n(0)$")
ax.set_xlabel("Mode number $n$")
fig.savefig(f"{path}power.png", dpi = 600)

shapeObject = shapeAnalysis(correlationData = (mean, dev), dt = 1) #the effective iterations will be deduced from the shape data
shapeObject.isClockwise = False #set to False as a hack to get the right sign for the correlation coefficients
shapeObject.meanRadius = meanRadius #the only information from real space

flockSpeed = float(params['v0'])/shapeObject.meanRadius
print(f"With mean radius of {shapeObject.meanRadius:.2f}, we can calculate up to {int(np.pi*shapeObject.meanRadius)} modes")

whichZero = 6
fitModeMin, fitModeMax = 8, 130
fitPowers = [-4, -2, 0, 1, 2, 1, 2] #guesses for the powers for the power law of each fitting parameter
shapeObject.analyzeCorrelations(modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, inits = None ) 

powerLawFits = [coef*(np.arange(1, modeMax, dtype=float)**power) for coef, power in zip(shapeObject.fitParamsPowerLawCoefs, shapeObject.fitParamsPowers)]
newInits = np.array(powerLawFits).transpose()
shapeObject.analyzeCorrelations(modeMax, whichZero, fitModeMin, fitModeMax, fitPowers, inits = newInits )  #use better initial conditions

shapeObject.figParams(path, qArray, flockSpeed, zoom = False)
shapeObject.figParams(path, qArray, flockSpeed, zoom = True)
shapeObject.figDispersion(path, qArray)
shapeObject.figAutoCorrelations(path, qArray)
print(f"Done making plots for {path}")

analysisDict = shapeObject.prepareAnalysisDict()
np.save(f'{path}zero{whichZero}_analysis.npy', analysisDict)
print(f"Saved analysis data to {path}.")