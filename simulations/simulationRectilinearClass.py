#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np

# import alphashape
from tqdm import tqdm
import alphashape

from fishSimulateFunctions import normalizeAngle, polarizationOrderParameter, getUpperBoundary2, shapePercentageOrderParameter
from cellListLogic import findNeighbours

"""
Alpha shapes are often used to generalize bounding polygons containing sets of points. 
The alpha parameter is defined as the value a, such that an edge of a disk of radius 1/a can be drawn between any two edge members of a set of points and still contain all the points.
Returns shapely.Polygon
https://pypi.org/project/alphashape/
https://en.wikipedia.org/wiki/Alpha_shape
"""

class fishSimulationRect:
    def __init__(self, params, iPos = None, iOrient = None):

        self.N = params["N"]
        self.Lx = params["Lx"]
        self.Ly = params["Ly"]
        self.rr = params["rr"]
        self.ro = params["ro"]
        self.ra = params["ra"]
        self.dt = params["dt"]
        self.v0 = params["v0"]
        self.sigma = params["sigma"]
        self.alpha = params["alpha"]
        self.omega = params["omega"]
        self.iterations = params["iterations"]
        self.alphaParameter = params["alphaParameter"]
        self.boundaryDynamics = params.get("boundaryDynamics", False)  # Default to False if not provided

        if "seed" in params:
            self.seed = params["seed"]
            np.random.seed(self.seed)

        if iPos is None:
            iPos = (np.random.rand(self.N, 2)).astype(np.float32)
            iPos[:,0] = iPos[:,0]*self.Lx # length in x direction
            iPos[:,1] = iPos[:,1]*self.Ly/2 # length in y direction
            self.pos = iPos
        else:
            self.pos = iPos
        if iOrient is None:
            # self.orient = np.random.uniform(-np.pi, np.pi, size = self.N).astype(np.float32)
            self.orient = np.zeros(self.N).astype(np.float32)
        else:
            self.orient = iOrient

    def prepareParamsDict(self):
        params = {
            "rr": self.rr,
            "ro": self.ro,
            "ra": self.ra,
            "dt": self.dt,
            "v0": self.v0,
            "sigma": self.sigma,
            "alpha": self.alpha,
            "omega": self.omega,
            "L": self.L,
            "N": self.N,
            "iterations": self.iterations,
            "alphaParameter": self.alphaParameter
        }
        return params
    
    def turner(self, angs):
        dt = self.dt
        big = angs > +self.omega*dt #turning faster than allowed
        small = angs < -self.omega*dt
        return big*self.omega*dt - small*self.omega*dt + ~(small | big)*angs

    def simulateContinuous(self):
        v0 = self.v0

        success = True
        polarizations = np.zeros(self.iterations)
        yCenters = np.zeros(self.iterations)
        shapePercentages = np.zeros(self.iterations)
        for i in tqdm(range(self.iterations), ascii=True):
            pos = self.pos
            orient = self.orient

            _, _, newAngles = findNeighbours(pos, orient, self.Lx, self.Ly, rr = self.rr, ro = self.ro, ra = self.ra, alpha = self.alpha, boundaryDynamics = self.boundaryDynamics)
            angleDisp = newAngles - orient + np.random.vonmises(0, 1/(self.sigma**2), size = self.N)
            orient += self.turner(normalizeAngle(angleDisp)) #take max turning speed into consideration
            cos, sin= np.cos(orient), np.sin(orient)
            cos, sin= np.cos(orient), np.sin(orient)
            pos[:,0] += cos*v0
            pos[:,1] += sin*v0
            pos[:, 0] -= self.Lx * (pos[:, 0] // self.Lx)
            pos[:, 1] -= self.Ly * (pos[:, 1] // self.Ly)

            #Update simulation state
            self.pos = pos
            self.orient = orient

            polarizations[i] = polarizationOrderParameter(pos, orient)
            if self.boundaryDynamics:
                contourPoints, shapePercentage = getUpperBoundary2(pos, self.Lx, margin = 7)
            else:
                contourPoints = alphashape.alphashape(pos, alpha = self.alphaParameter) #of type shapely.Polygon
                shapePercentage, _ = shapePercentageOrderParameter(contourPoints)

            shapePercentages[i] = shapePercentage

            yCenters[i] = np.mean(pos[:, 1])  # Store the mean y-coordinate of the fish

            yield (pos, orient, contourPoints)
        #When the generating loop is exhausted, we send health details of simulation
        return (success, i + 1, polarizations, yCenters/self.Ly, shapePercentages) 
        #i + 1 since this is the value at which things are not computed. if run was successful i + 1 = iterations
