#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
import alphashape
from tqdm import tqdm

from fishSimulateFunctions import pointer, normalizeAngle, polarizationOrderParameter, millingOrderParameter

"""
Alpha shapes are often used to generalize bounding polygons containing sets of points. 
The alpha parameter is defined as the value a, such that an edge of a disk of radius 1/a can be drawn between any two edge members of a set of points and still contain all the points.
Returns shapely.Polygon
https://pypi.org/project/alphashape/
https://en.wikipedia.org/wiki/Alpha_shape
"""

class fishSimulation:
    def __init__(self, params, iPos = None, iOrient = None):

        self.N = params["N"]
        self.L = params["L"]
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
        if "seed" in params:
            self.seed = params["seed"]
            np.random.seed(self.seed)

        if iPos is None:
            self.pos = self.randomPositions()
        else:
            self.pos = iPos
        if iOrient is None:
            self.orient = np.angle((self.pos[:,1]-self.L/2) -1j*(self.pos[:,0]-self.L/2))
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
    
    def randomPositions(self):
        posAngs = np.random.uniform(-np.pi, np.pi, size = self.N).astype(np.float16) #precision up to 10^(-5)
        r1 = self.ro/2
        r2 = np.sqrt(r1**2+self.N/4)
        posRads = np.random.uniform(r1, 1.2*r2, size = self.N).astype(np.float16)
        iPos = np.full((self.N, 2), 0.5*self.L)
        iPos[:,0] += posRads*np.cos(posAngs)
        iPos[:,1] += posRads*np.sin(posAngs)
        return iPos
    
    def turner(self, angs):
        omega = self.omega
        dt = self.dt
        big = angs > +omega*dt #turning faster than allowed
        small = angs < -omega*dt
        return big*omega*dt - small*omega*dt + ~(small | big)*angs

    def computeTerm(self, zMat, kind):
        pos = self.pos
        pointers = pointer(pos[zMat.row], pos[zMat.col]) #points from row elem (current) to col elem (nbr)
        compareWith = np.exp(-1j*self.orient[zMat.row]) #complex conjugate of vector pointing along orientation of current fish
        canSee = np.abs(np.angle(pointers*compareWith)) < self.alpha/2
        r, c = zMat.row[canSee], zMat.col[canSee] #eliminate those which cannot be seen

        if kind == 'r':
            d = -(pointers/zMat.data)[canSee] #negative sign to account for repulsion
        elif kind == 'a':
            d = +(pointers/zMat.data)[canSee]
        elif kind == 'o':
            d = np.exp(self.orient[zMat.col]*1j)[canSee] #Orientations of the visible fish nbr
        interactionMatrix = sparse.coo_matrix((d, (r, c)), shape = (self.N, self.N))
        return np.squeeze(np.asarray(interactionMatrix.sum(axis=1))) #sum over nbrs

    #Hint: Column elements are the neighbours of the row element which is the fish in consideration
    ###Pointers needs to account for boundary conditions
    def computeNewDirection(self, tree):
        N = self.N
        dist = tree.sparse_distance_matrix(tree, max_distance = self.ra, output_type = 'coo_matrix')
        dist.eliminate_zeros() #max distance of interest, zero is when row equals column

        r, c, d = dist.row, dist.col, dist.data
        assert (r!=c).all(), "removal of diagonal entries of tree failed"
        repInds = d <= self.rr #repulsion zone
        zr = sparse.coo_matrix((d[repInds], (r[repInds], c[repInds])), shape = (N,N))
        repulsionTerm = self.computeTerm(zr, 'r')
        notRepelled = repulsionTerm[r] == 0
        toKeep = (~repInds) & notRepelled #remove the fishes who have already been repelled
        r, c, d = r[toKeep], c[toKeep], d[toKeep]

        oriInds = d <= self.ro #orientation zone
        zo = sparse.coo_matrix((d[oriInds], (r[oriInds], c[oriInds])), shape = (N,N))
        orientationTerm = self.computeTerm(zo, 'o')

        attInds = d > self.ro #attraction zone
        za = sparse.coo_matrix((d[attInds], (r[attInds], c[attInds])), shape = (N,N))
        attractionTerm = self.computeTerm(za, 'a')

        rep = repulsionTerm != 0
        att = attractionTerm != 0
        ori = orientationTerm != 0
        assert (~((att|ori)&rep)).all(), "an attraction/orientation term along with a repulsion term"
        final = repulsionTerm + + attractionTerm + orientationTerm + ~(rep|att|ori) * np.exp(1j*self.orient)
        #Cousin's paper says we should take half of att plus ori, but the half factor doesn't make a difference since its only the direction that matters
        return final

    def simulateContinuous(self):
        N = self.N
        L = self.L
        v0 = self.v0

        success = True
        polarizations = np.zeros(self.iterations)
        millings = np.zeros(self.iterations)
        shapePercentages = np.zeros(self.iterations)
        for i in tqdm(range(self.iterations), ascii=True):
            pos = self.pos
            orient = self.orient
            shape = alphashape.alphashape(pos, alpha = self.alphaParameter) #of type shapely.Polygon

            tree = cKDTree(pos, boxsize=[L,L])
            newDirection = self.computeNewDirection(tree)
            angleDisp = np.angle(newDirection) - orient + np.random.vonmises(0, 1/(self.sigma**2), size=N)
            orient += self.turner(normalizeAngle(angleDisp)) #take max turning speed into consideration
            cos, sin= np.cos(orient), np.sin(orient)
            comXMove = v0*np.sum(cos)/N
            comYMove = v0*np.sum(sin)/N
            pos[:,0] += cos*v0 - comXMove #subtract center of mass
            pos[:,1] += sin*v0 - comYMove

            if any(pos[:,0]<0) or any(pos[:,0]>L):
                print(f"S{self.seed}: Fishes go through x boundary at iteration {i}")
            if any(pos[:,1]<0) or any(pos[:,1]>L):
                print(f"S{self.seed}: Fishes go through y boundary at iteration {i}")
            pos[pos>L] -= L
            pos[pos<0] += L #ckdtree will break otherwise

            #Update simulation state
            self.pos = pos
            self.orient = orient
            polarizations[i] = polarizationOrderParameter(pos, orient)
            millings[i] = millingOrderParameter(pos - L/2, orient)

            #Health checks:
            if shape.geom_type == 'MultiPolygon': #two polygons detected, normally type is 'Polygon'
                print(f"S{self.seed}: Contour breaks into several polygons at iteration {i}")
                areaTotal = 0
                areaMax = 0
                for polyIndex, polygon in enumerate(shape.geoms):
                    if polygon.area > areaMax:
                        areaMax = polygon.area
                    areaTotal += polygon.area
                shapePercentages[i] = areaMax/areaTotal
                print(f"S{self.seed}: Shapes broken with biggest shape having {shapePercentages[i]:2f} percentage area")
                if shapePercentages[i] < 0.9:
                    print(f"S{self.seed}: Flock too broken at iteration {i}")
                    success = False
                    break
            else: #single shape so all area is 100% in it.
                shapePercentages[i] = 1.0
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
        return (success, i, polarizations, millings, shapePercentages) 
