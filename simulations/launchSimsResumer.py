#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from sys import platform
import os
import pickle
from multiprocessing import Pool
import numpy as np
import matplotlib.pyplot as plt
# from tqdm import tqdm

from simulationClass import fishSimulation
# from simulationRectilinearClass import fishSimulationRect
import init_phycalc
from fishSimulateFunctions import makerOrderParameterPlot
from fishTools.fileManagement import createFolder, writeRowsToCSV, REPO_PATH, loadDictFromCSV, readSimulationPickle

pickle.DEFAULT_PROTOCOL = pickle.HIGHEST_PROTOCOL
plt.ioff() #turn off interactive mode

def launchCompute(seed):
    createFolder(f'{folder}run{seed}')
    temp = params.copy()
    temp['seed'] = seed
    simulator = fishSimulation(temp, iPos = resumingPos, iOrient = resumingOrient)
    # simulator = fishSimulationRect(temp)
    gen = simulator.simulateContinuous() #create a generator
    with open(f"{folder}run{seed}/{fileName}{seed}.pkl", "wb") as f: #use ab to append
        while True:
            try:
                result = next(gen)
                pickle.dump(result, f)
            except StopIteration as e: #The generator is exhausted
                successBool, endIter, polarizations, millings, shapePercentages = e.value  # Capture the returned value
                break  # Exit loop when generator is exhausted
                # if the run was successful, endIter is iteration.
    print(f"Final success of run {seed}: {successBool}")
    with open(f"{folder}run{seed}/{fileName}orders.pkl", "wb") as f:
        allOrders = np.array([polarizations[:endIter], millings[:endIter], shapePercentages[:endIter]])
        pickle.dump(allOrders, f)
    fig = makerOrderParameterPlot(polarizations[:endIter], millings[:endIter], shapePercentages[:endIter])
    fig.savefig(f"{folder}run{seed}/{fileName}{seed}_order", dpi = 500, bbox_inches="tight")
    plt.close(fig)
    return (successBool, endIter)

if platform=='darwin': #mac
    numRealizations = 12
    nProcesses = min(numRealizations, 8)
else:
    numRealizations = 12
    nProcesses = min(numRealizations, 25)

####CHANGE THESE:
runType = 'saves' # Options: 'saves' and 'savesRect'
newF = 'may14'
targetSeed = 2
fileNamePrefix = ""
resumeIter = 10610
newFName = '26mar27'

parentFolder = os.path.join(REPO_PATH, f"simulations/{runType}/{newF}/")
paramsLoaded = loadDictFromCSV(f"{parentFolder}{fileNamePrefix}params.csv")
params = {
    "rr": float(paramsLoaded['rr']), #radius of repulsion zone
    "ro": float(paramsLoaded['ro']), #radius of orientation zone
    "ra": float(paramsLoaded['ra']), # 7 radius of attraction zone
    "dt": float(paramsLoaded['dt']),
    "v0": float(paramsLoaded['v0']), # 25 should always be smaller than rr/dt
    "sigma": float(paramsLoaded['sigma']), #strength of noise
    "alpha": float(paramsLoaded['alpha']), #field of perception
    "omega": float(paramsLoaded['omega']), #max turning speed in radians per unit time
    "L": float(paramsLoaded['L']),
    "N": int(paramsLoaded['N']),
    "iterations": int(paramsLoaded['iterations']),
    "alphaParameter": float(paramsLoaded['alphaParameter'])
}
poss, orients, _ = readSimulationPickle(f"{parentFolder}run{targetSeed}/{fileNamePrefix}{targetSeed}.pkl", endIter = resumeIter)
print(f"Done reading target file {targetSeed} from {newF}")
resumingPos = poss[-1]
resumingOrient = orients[-1]

folder = os.path.join(REPO_PATH, f"simulations/saves/{newF}_{newFName}/")
createFolder(folder) #makes folder only if it does not already exist
fileName = ""

if __name__ == '__main__':
    writeRowsToCSV(f"{folder}{fileName}params.csv", [params.keys(), params.values()])
    with Pool(processes = nProcesses) as pool: # Create a pool of processes
        # Map the function to the array elements
        healthParametersOfAll = pool.map(launchCompute, list(range(numRealizations))) #use integers 0 to numRealizations as the seed value
        successList, endIters = zip(*healthParametersOfAll)
        # successList = pool.map(launchCompute, list(range(numRealizations))) #use integers 0 to numRealizations as the seed value
    writeRowsToCSV(f"{folder}{fileName}successes.csv", [successList, endIters]) #write the booleans of whether the runs were a success and should be data analysed. Also Final value of the iteration where run ended