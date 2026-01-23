#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np

# import alphashape
from tqdm import tqdm
import alphashape

from fishSimulateFunctions import normalizeAngle, getUpperBoundary, shapePercentageOrderParameter, checkUpperBoundary, polarizationOrderParameter, millingOrderParameter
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
        self.noShapes = params.get("noShapes", False)  # Default to False if not provided

        self.Lx = params.get("Lx", None)
        self.Ly = params.get("Ly", None)

        if self.Lx is None or self.Ly is None:
            self.Lx = params["L"]
            self.Ly = params["L"]
        
        self.L = 0.5*(self.Lx + self.Ly)

        if "seed" in params:
            self.seed = params["seed"]
            np.random.seed(self.seed)

        self.initializeFish(iPos, iOrient)
    
    def initializeFish(self, iPos, iOrient):

        if self.boundaryDynamics:
            if iPos is None:
                iPos = (np.random.rand(self.N, 2)).astype(np.float32)
                iPos[:,0] = iPos[:,0]*self.Lx # length in x direction
                iPos[:,1] = iPos[:,1]*2*self.Ly/3 # length in y direction
                self.pos = iPos
            else:
                self.pos = iPos
            if iOrient is None:
                self.orient = np.zeros(self.N).astype(np.float32)
            else:
                self.orient = iOrient
        else:
            if iPos is None:

                
                posAngs = np.random.uniform(-np.pi, np.pi, size = self.N).astype(np.float16) #precision up to 10^(-5)

                #MILLING WITH SWARMING CORE AND AROUND 20K FISH
                # r1 = self.ro/2
                # r2 = np.sqrt(r1**2+self.N/4)
                # posRads = np.random.uniform(r1, 1.2*r2, size = self.N).astype(np.float16)

                #MILLING WITH SWARMING CORE AND AROUND 50K FISH
                # r1 = 2*self.ro
                # r2 = np.sqrt(r1**2+self.N/3)
                # posRads = np.random.uniform(r1, 1.2*r2, size = self.N).astype(np.float16)

                #USE FOR MILLING WITH HOLE
                r1 = self.ro
                r2 = np.sqrt(r1**2+ self.N/2)
                posRads = np.random.uniform(r1, 1.6*r2, size = self.N).astype(np.float16)

                iPos = np.full((self.N, 2), 0.5*self.L)
                iPos[:,0] += posRads*np.cos(posAngs)
                iPos[:,1] += posRads*np.sin(posAngs)
                self.pos = iPos
            else:
                self.pos = iPos
            if iOrient is None:
                self.orient = np.angle((self.pos[:,1]-self.L/2) -1j*(self.pos[:,0]-self.L/2))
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
        if self.boundaryDynamics:
            return self.simulateContinuousBoundary()
        else:
            return self.simulateContinuousNoBoundary()
    
    def simulateContinuousNoBoundary(self):
        v0 = self.v0

        success = True
        polarizations = np.zeros(self.iterations)
        millings = np.zeros(self.iterations)
        shapePercentages = np.zeros(self.iterations)
        for i in tqdm(range(self.iterations), ascii=True):
            pos = self.pos
            orient = self.orient

            _, _, newAngles = findNeighbours(pos, orient, self.Lx, self.Ly, rr = self.rr, ro = self.ro, ra = self.ra, alpha = self.alpha, guidePortion = None)
            angleDisp = newAngles - orient + np.random.vonmises(0, 1/(self.sigma**2), size = self.N)
            orient += self.turner(normalizeAngle(angleDisp)) #take max turning speed into consideration
            cos, sin= np.cos(orient), np.sin(orient)

            comXMove = v0*np.sum(cos)/self.N
            pos[:,0] += cos*v0 - comXMove
            comYMove = v0*np.sum(sin)/self.N
            pos[:,1] += sin*v0 - comYMove

            if any(pos[:,0]<0) or any(pos[:,0]>self.Lx):
                print(f"S{self.seed}: Fishes go through x boundary at iteration {i}")
            if any(pos[:,1]<0) or any(pos[:,1]>self.Ly):
                print(f"S{self.seed}: Fishes go through y boundary at iteration {i}")

            pos[:, 0] -= self.Lx * (pos[:, 0] // self.Lx)
            pos[:, 1] -= self.Ly * (pos[:, 1] // self.Ly)

            #Update simulation state
            self.pos = pos
            self.orient = orient

            if not self.noShapes:
                shape = alphashape.alphashape(pos, alpha = self.alphaParameter) #of type shapely.Polygon
                shapePercentage, _ = shapePercentageOrderParameter(shape)
            else:
                shape = []
                shapePercentage = 0.0

            shapePercentages[i] = shapePercentage
            polarizations[i] = polarizationOrderParameter(pos, orient)
            cPos = pos - np.array([self.Lx/2, self.Ly/2])
            millings[i] = millingOrderParameter(cPos, orient)

            #Health checks:
            if not self.noShapes:
                if shapePercentages[i] < 1: #two polygons detected, normally type is 'Polygon'
                    print(f"S{self.seed}: Shapes broken, biggest shape has {shapePercentages[i]:2f} fractional area")
                if shapePercentages[i] < 0.9:
                    print(f"S{self.seed}: Flock too broken at iteration {i}")
                    success = False
                    break
                if polarizations[i] > 0.8:
                    print(f"S{self.seed}: Flock polarized at iteration {i}")
                    success = False
                    break
                if millings[i] < 0.1:
                    print(f"S{self.seed}: Flock angular velocity drops to {millings[i]:.2e} at iteration {i}")
                    success = False
                    break

            yield (pos, orient, shape)
        #When the generating loop is exhausted, we send health details of simulation
        return (success, i + 1, polarizations, millings, shapePercentages) 
        #i + 1 since this is the value at which things are not computed. if run was successful i + 1 = iterations

    def simulateContinuousBoundary(self):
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

            if not success:
                break

            angleDisp = newAngles - orient + np.random.vonmises(0, 1/(self.sigma**2), size = self.N)
            orient += self.turner(normalizeAngle(angleDisp)) #take max turning speed into consideration
            cos, sin= np.cos(orient), np.sin(orient)
        

            if self.boundaryDynamics:
                pos[:,0] += cos*v0
            else: # subtract the center of mass movement
                comXMove = v0*np.sum(cos)/self.N
                print(cos, comXMove, v0)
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
            elif not self.noShapes:
                contourPoints = alphashape.alphashape(pos, alpha = self.alphaParameter) #of type shapely.Polygon
                shapePercentage, _ = shapePercentageOrderParameter(contourPoints)
            else:
                contourPoints = []
                shapePercentage = 0.0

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
