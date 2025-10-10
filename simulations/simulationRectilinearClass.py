#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np

# import alphashape
from tqdm import tqdm
import alphashape

from fishSimulateFunctions import normalizeAngle, getUpperBoundary, shapePercentageOrderParameter, checkUpperBoundary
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
        self.params = params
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
            iPos[:,1] = iPos[:,1]*2*self.Ly/3 # length in y direction
            self.pos = iPos
        else:
            self.pos = iPos
        if iOrient is None:
            # self.orient = np.random.uniform(-np.pi, np.pi, size = self.N).astype(np.float32)
            self.orient = np.zeros(self.N).astype(np.float32)
        else:
            self.orient = iOrient

    def prepareParamsDict(self):
        return self.params
    
    def getGuidePortion(self):
        if not self.boundaryDynamics:
            return None
        if "guidePortionFromBottom" in self.params: # guide the fish if they are less than a fixed value above the bottom
            return self.params["guidePortionFromBottom"]
        if "guidePortionFromLast" in self.params: # guide the fish if they are less than a fixed value above the most bottom fish
            bottomYValue = min(self.pos[:,1])
            return bottomYValue + self.params["guidePortionFromLast"]

    def turner(self, angs):
        dt = self.dt
        big = angs > +self.omega*dt #turning faster than allowed
        small = angs < -self.omega*dt
        return big*self.omega*dt - small*self.omega*dt + ~(small | big)*angs

    def simulateContinuous(self):
        v0 = self.v0

        success = True
        # polarizations = np.zeros(self.iterations)
        # yCenters = np.zeros(self.iterations)
        polXs = np.zeros(self.iterations)
        polYs = np.zeros(self.iterations)
        shapePercentages = np.zeros(self.iterations)
        for i in tqdm(range(self.iterations), ascii=True):
            pos = self.pos
            orient = self.orient

            guidePortion = self.getGuidePortion()

            _, _, newAngles = findNeighbours(pos, orient, self.Lx, self.Ly, rr = self.rr, ro = self.ro, ra = self.ra, alpha = self.alpha, guidePortion = guidePortion)
            angleDisp = newAngles - orient + np.random.vonmises(0, 1/(self.sigma**2), size = self.N)
            orient += self.turner(normalizeAngle(angleDisp)) #take max turning speed into consideration
            cos, sin= np.cos(orient), np.sin(orient)
            cos, sin= np.cos(orient), np.sin(orient)

            if self.boundaryDynamics:
                pos[:,0] += cos*v0
            else: # subtract the center of mass movement
                comXMove = v0*np.sum(cos)/self.N
                pos[:,0] += cos*v0 - comXMove

            comYMove = v0*np.sum(sin)/self.N
            pos[:,1] += sin*v0 - comYMove
            pos[:, 0] -= self.Lx * (pos[:, 0] // self.Lx)
            pos[:, 1] -= self.Ly * (pos[:, 1] // self.Ly)

            #Update simulation state
            self.pos = pos
            self.orient = orient

            if self.boundaryDynamics:
                contourPoints, shapePercentage = getUpperBoundary(pos, self.Lx, margin = guidePortion, alpha = self.alphaParameter)
                if not checkUpperBoundary(contourPoints, self.Lx): # if boundary detection failed
                    print(f's{self.seed} iter{i}: upper boundary failed to be detected, trying alpha 0.1')
                    contourPoints, shapePercentage = getUpperBoundary(pos, self.Lx, margin = 7, alpha = 0.1)
            else:
                contourPoints = alphashape.alphashape(pos, alpha = self.alphaParameter) #of type shapely.Polygon
                shapePercentage, _ = shapePercentageOrderParameter(contourPoints)

            shapePercentages[i] = shapePercentage
            # polarizations[i] = polarizationOrderParameter(pos, orient)
            meanPol = np.mean(np.exp(1j*orient))
            polXs[i] = meanPol.real
            polYs[i] = meanPol.imag

            # yCenters[i] = np.mean(pos[:, 1])  # Store the mean y-coordinate of the fish

            yield (pos, orient, contourPoints, guidePortion)
            # yield (pos, orient, [])
        #When the generating loop is exhausted, we send health details of simulation
        return (success, i + 1, polXs, polYs, shapePercentages) 
        #i + 1 since this is the value at which things are not computed. if run was successful i + 1 = iterations
