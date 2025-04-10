
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
import dedalus.public as d3
import matplotlib.pyplot as plt
from scipy.signal import correlate
import scipy.fftpack as fft

def normalizedTimeCorrelation(x):
    """
    Compute the time-correlation array <x(t)x(t+T)> for a time series x.

    Parameters:
        x (numpy.ndarray): The input time series.

    Returns:
        numpy.ndarray: The time-correlation array as a function of lag T.
    """
    n = len(x)
    x = x - np.mean(x)       # Demean the time series
    correlation = correlate(x, x, mode = 'full', method = 'fft')
    normalizer = np.arange(n, 0, -1)  # Generates [n, n-1, ..., 1], this is required because of scipy's generated fft.
    return correlation[n-1:]/normalizer #Returns only non-negative lags.

def noise(t):
    #noise = sigma*np.sqrt(timestep)*(np.random.RandomState().randn(Ny)+1j*np.random.RandomState().randn(Ny))
    noise = sigma*(np.random.randn(Ny)+1j*np.random.randn(Ny))
    return noise

def theoryCalcs():
    sqd = np.sqrt(4*v0*v1*beta**2 + (ll-v0)**2)

    om1P = (v0+ll+sqd)/2
    om1N = (v0+ll-sqd)/2

    gammaPart = 2*beta*gamma*v1*v0/sqd
    om2P = (1+beta**2)*((D-K)*sqd - (D+K)*(ll - v0))/(2*sqd) + gammaPart
    om2N = (1+beta**2)*((D-K)*sqd + (D+K)*(ll - v0))/(2*sqd) - gammaPart

    qy1 = 2*D*beta*(1+beta**2)/(ll - v0 + sqd) + gamma
    qy2 = 2*D*beta*(1+beta**2)/(ll - v0 - sqd) + gamma
    return om1P, om1N, om2P, om2N, qy1, qy2

# Dedalus settings
dtype = np.complex128
Ny = 2048
dealias = 1 #Since this is a linear problem
Ly = 500
np.random.seed(21)

#Simulation parameters
sigma = 0.1
ll = 0.8 #lambda_1
v1 = 1.1
K = 9.7
D = 1.1
v0 = 1.0

beta = -0.1
gamma = 4.

q = 0.03
omega = 0.5
S = 1j*beta*q - gamma*q**2

om1P, om1N, om2P, om2N, qy1, qy2 = theoryCalcs()

print(f"penetration depth is {1/(qy1*q*q):.2f} and {1/(qy2*q*q):.2f}")
print(f"Frequencies are {om1P*q + 1j*om2P*q*q:.4f} and {om1N*q + 1j*om2N*q*q:.4f}")

# Create bases and domain
ycoord = d3.Coordinate('y')
dist = d3.Distributor(ycoord, dtype=dtype)
ybasis = d3.ChebyshevT(ycoord, size=Ny, bounds=(-Ly,0), dealias=dealias)
y = dist.local_grid(ybasis)

# Define fields
r = dist.Field(name='r', bases=ybasis)
n = dist.Field(name='n', bases=ybasis)
f = dist.Field(name='f', bases=ybasis)

# Define tau fields for boundary conditions
tau1 = dist.Field(name='tau1')  # Tau field for r
tau2 = dist.Field(name='tau2')  # Tau field for n
tau3 = dist.Field(name='tau3')  # Tau field for r
tau4 = dist.Field(name='tau4')  # Tau field for n

# Define shorthands for operators
dy = lambda A: d3.Differentiate(A, ycoord)
liftBasis = ybasis.derivative_basis(1)
lift = lambda A, n: d3.Lift(A, liftBasis, n)

# Define problem
problem = d3.LBVP([r, n, tau1, tau2, tau3, tau4], namespace=locals())

problem.add_equation("-1j*omega*r +1j*v0*q*r +v0*dy(n) +D*q*q*r -D*dy(dy(r)) + lift(tau2,-1) + lift(tau3,-2) = 0") #-2 also works for this one
problem.add_equation("-1j*omega*n +1j*ll*q*n +v1*dy(r) +K*q*q*n -K*dy(dy(n)) + lift(tau1,-1) + lift(tau4,-2) = f") #-2 also works for this one

# Boundary Conditions:
problem.add_equation("-1j*omega*r(y=0) +1j*v0*q*r(y=0) - v0*S*n(y=0) = 0")
problem.add_equation("dy(r)(y=0) = 0")
problem.add_equation("r(y=-Ly) = 0")
problem.add_equation("n(y=-Ly) = 0")

fieldArraySize = len(f['g'])
f['g'] = noise(1)
# f.low_pass_filter()

# Build solver
solver = problem.build_solver()  # 4th order Runge-Kutta
solver.solve()

y_plot = ybasis.global_grid(dist, scale=1).ravel()
ng = n.allgather_data('g')
rg = r.allgather_data('g')
# Plot
if dist.comm.rank == 0:
    plt.figure(constrained_layout=True, figsize=(12, 8))
    plt.plot(y_plot, ng.T.real, label = r"Re $\delta n(q, y, \omega)$")
    plt.plot(y_plot, ng.T.imag, ':', label = r"Im $\delta n(q, y, \omega)$")
    plt.plot(y_plot, rg.T.real, label = r"Re $\delta \rho(q, y, \omega)$")
    plt.plot(y_plot, rg.T.imag, ':', label = r"Im $\delta \rho(q, y, \omega)$")
    plt.legend()
    plt.title(rf"BVP in Fourier space with $q={q}$ and $\omega = {omega}$")
    plt.xlim(-Ly,0)
    plt.show()

h = rg[-1]/S