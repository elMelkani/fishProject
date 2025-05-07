#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from sys import platform
# import argparse
# import getpass
import os
# from os.path import join
import pickle
from multiprocessing import Pool

import numpy as np
import matplotlib.pyplot as plt

from tqdm import tqdm

from simulationClass import fishSimulation

import init_phycalc
from fishSimulateFunctions import makerOrderParameterPlot
from fishTools.fileManagement import createFolder, writeRowsToCSV, REPO_PATH

pickle.DEFAULT_PROTOCOL = pickle.HIGHEST_PROTOCOL
plt.rcParams['savefig.dpi'] = 300  #500 is nice
plt.rcParams['savefig.format'] = 'jpeg' #jpeg is much faster, png is less compressed
plt.ioff() #turn off interactive mode
figSize = (8.0, 4.5)

def launchCompute(seed):
    createFolder(f'{folder}run{seed}')
    temp = params.copy()
    temp['seed'] = seed
    simulator = fishSimulation(temp)

    gen = simulator.simulateContinuous() #create a generator
    with open(f"{folder}run{seed}/{fileName}{seed}.pkl", "wb") as f: #use ab to append
        while True:
            try:
                result = next(gen)
                pickle.dump(result, f)
            except StopIteration as e: #The generator is exhausted
                successBool, endIter, polarizations, millings, nShapes = e.value  # Capture the returned value
                break  # Exit loop when generator is exhausted
    print(f"Final success of run {seed}: {successBool}")
    fig = makerOrderParameterPlot(polarizations, millings, nShapes)
    fig.savefig(f"{folder}run{seed}/{fileName}{seed}_order", dpi = 500, bbox_inches="tight")
    fig.close()
    return (successBool, endIter)

saveFile = True
if platform=='darwin': #mac
    numRealizations = 12
    nProcesses = min(numRealizations, 8)
else:
    numRealizations = 12
    nProcesses = min(numRealizations, 25)
    saveFile = True

N, iterations = 16000, 50000
print(f"N: {N} & iters: {iterations}")

params = {
    "rr": 1.0, #radius of repulsion zone
    "ro": 6.0, #radius of orientation zone
    "ra": 6.05, #radius of attraction zone
    "dt": 1.0,
    "v0": 0.1, #should always be smaller than rr/dt
    "sigma": 0.15, #strength of noise
    "alpha": np.pi*250/180, #field of perception
    "omega": np.pi*20/180, #max turning speed in radians per unit time
    "L": 2*np.sqrt(N), # twice times the diameter of 100% efficiently packed disks. Increased by 10% to provide more margin for error.
    "N": N,
    "iterations": iterations,
    "alphaParameter": 0.3
}

newF = 'may5'
folder = os.path.join(REPO_PATH, f"simulations/saves/{newF}/")
createFolder(folder) #makes folder only if it does not already exist

fileName = ""

if __name__ == '__main__':
    writeRowsToCSV(f"{folder}{fileName}params.csv", [params.keys(), params.values()])
    with Pool(processes = nProcesses) as pool: # Create a pool of processes
        # Map the function to the array elements
        healthParametersOfAll = pool.map(launchCompute, list(range(numRealizations))) #use integers 0 to numRealizations as the seed value
        successList, endIters = zip(*healthParametersOfAll)
        # successList = pool.map(launchCompute, list(range(numRealizations))) #use integers 0 to numRealizations as the seed value
        # successList = zip(*healthParametersOfAll)
    writeRowsToCSV(f"{folder}{fileName}successes.csv", [successList, endIters]) #write the booleans of whether the runs were a success and should be data analysed. Also Final value of the iteration where run ended
