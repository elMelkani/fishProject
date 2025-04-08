#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from sys import platform
import argparse
import getpass
from os.path import join
import pickle

import numpy as np

from tqdm import tqdm

from simulationClass import fishSimulation

pickle.DEFAULT_PROTOCOL = pickle.HIGHEST_PROTOCOL

if platform=='darwin':
    #Direction principale pour faire tourner le code en local
    home_path = "/Volumes/Home Bartololab3/fishSims/"
    SHARED_PATH = "/Volumes/Shared Bartololab3/fishSims/"
    print(f'Local : {platform}')
else:
    #Direction principale pour faire tourner le code sur phycalc2
    home_path = f"/partages/Bartololab3/Homes/{getpass.getuser()}/"
    SHARED_PATH = "/partages/Bartololab3/Shared/Fish/"
    print(f'Remote : {platform}')
print(f"Shared path : {SHARED_PATH}")
MAIN_PATH = join(home_path, "fishSims/saves")

N = 1800
L = 2*np.sqrt(N) # twice times the diameter

rr = 1.0 #radius of repulsion zone
ro = rr + 6 #radius of orientation zone
ra = ro + 0.03 #radius of attraction zone

dt = 1.0
v0 = 0.1*rr/dt #should always be smaller than rr/dt

iterations = 100
sigma = 0.3 #strength of noise
alpha = np.pi*250/180
alphaBy2 = alpha/2 #half the field of perception
omega = np.pi*20/180 #max turning speed in radians per unit time

alphaParameter = 0.3/rr

if __name__ == '__main__':
    print("N: ",N)
    print("iters: ", iterations)
    seed = 21
    np.random.seed(seed)

    params = {
    "rr": rr,
    "ro": ro,
    "ra": ra,
    "dt": dt,
    "v0": v0,
    "sigma": sigma,
    "alpha": alpha,
    "omega": omega,
    "L": L,
    "seed": seed,
    "N": N,
    "iterations": iterations,
    "alphaParameter": alphaParameter
    }

    fileName = f"Iters{iterations}_N{N}_Seed{seed}"
    simulator = fishSimulation(params)
    pickle.dump(params, open(f"../saves/Params_{fileName}.pkl", 'wb'))
    with open(f"../saves/{fileName}.pkl", "wb") as f: #use ab to append
        for result in simulator.simulateContinuous():
            pickle.dump(result, f)
        print("Done.")
