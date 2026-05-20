from tracemalloc import start
import numpy as np
import pickle
import tqdm
from pathlib import Path
from scipy.ndimage import gaussian_filter
from shapely.geometry import Point, Polygon

from fishTools.fileManagement import loadDictFromCSV, REPO_PATH, readSimulationPickle, createFolder

class CoarseGrainer:
    def __init__(self, pickle_file, params=None):
        self.pickle_file = pickle_file
        self.params = params
        self.poss = None
        self.orients = None
        self.shapes = None
        # self._load_data()

    def loaddata(self, startIter, endIter):
        poss, orients, shapes = readSimulationPickle(self.pickle_file, endIter)
        
        self.poss = np.array(poss)[startIter:]
        self.orients = np.array(orients)[startIter:]
        self.shapes = np.array(shapes)[startIter:]
        
        print(f"Loaded data with shape: positions {self.poss.shape}, orientations {self.orients.shape}")

    def coarseGrain(self, coarseGrainingSpecification): #The one to use!

        self.coarseGrainingSpecification = coarseGrainingSpecification
        sigma = coarseGrainingSpecification['sigma']
        N_grid = coarseGrainingSpecification['N_grid']
        densityThreshold = coarseGrainingSpecification['densityThreshold'] # for normalizing polarization field
        normalizationThreshold = coarseGrainingSpecification.get('normalizationThreshold', None) # for normalizing density field, optional

        n_frames, n_particles, _ = self.poss.shape

        rho = np.zeros((n_frames, N_grid, N_grid)) # (t, y, x)
        p = np.zeros((n_frames, N_grid, N_grid, 2)) # (t, y, x, 2)
        denominators = np.zeros((n_frames, N_grid, N_grid)) # (t, y, x) # for correcting fields near edges
        normalizedRho = np.zeros((n_frames, N_grid, N_grid))
        
        # Create orientation vectors [cos(θ), sin(θ)]
        p_vectors = np.stack((np.cos(self.orients), np.sin(self.orients)), axis=-1)
        
        # Define grid
        min_xy = self.poss.reshape(-1, 2).min(axis=0) # minimum x and minimum y
        max_xy = self.poss.reshape(-1, 2).max(axis=0) # maximum x and maximum y
        grid_x = np.linspace(min_xy[0], max_xy[0], N_grid)
        grid_y = np.linspace(min_xy[1], max_xy[1], N_grid)
        dx = grid_x[1] - grid_x[0]
        dy = grid_y[1] - grid_y[0]
        cell_area = dx * dy
        
        # Convert sigma from physical units to grid units
        sigmas = [sigma / dx, sigma / dy]
        XX, YY = np.meshgrid(grid_x, grid_y)

        shapeMasks = []
        for t in tqdm.tqdm(range(n_frames), desc="Coarse-graining frames", ascii=True):
            # Get shape polygon for current frame
            # shape_mask = np.zeros((N_grid, N_grid), dtype=bool)
            shape_mask = np.zeros((N_grid, N_grid), dtype=float)
            shape_polygon = self.shapes[t]
            for i in range(N_grid):
                for j in range(N_grid):
                    # if shape_polygon.contains(Point(XX[i,j], YY[i,j])):
                    #     shape_mask[i, j] = True
                    # construct grid cell polygon
                    x = XX[i, j]
                    y = YY[i, j]
                    cell = Polygon([
                        (x - dx/2, y - dy/2),
                        (x + dx/2, y - dy/2),
                        (x + dx/2, y + dy/2),
                        (x - dx/2, y + dy/2)
                    ])
                    inter = shape_polygon.intersection(cell)

                    if not inter.is_empty:
                        shape_mask[i, j] = inter.area / cell_area
            shapeMasks.append(shape_mask)

            denominators[t] = gaussian_filter(shape_mask, sigma=sigmas, mode='nearest') # to correct for fields becoming smaller near boundaries
            # Create delta function grids (particle positions as point masses)
            rho_delta = np.zeros((N_grid, N_grid))
            w_delta = np.zeros((N_grid, N_grid, 2)) # w is rho times p
            
            # Convert particle positions to grid indices - FIXED ORDER
            # Note: grid_x corresponds to dimension 1, grid_y to dimension 0
            x_indices = np.clip(((self.poss[t, :, 0] - min_xy[0]) / dx).astype(int), 0, N_grid - 1)
            y_indices = np.clip(((self.poss[t, :, 1] - min_xy[1]) / dy).astype(int), 0, N_grid - 1)
            
            # Accumulate particles at grid points - FIXED INDEXING
            for i in range(n_particles):
                xi, yi = x_indices[i], y_indices[i]
                # Note: arrays are indexed as [y, x] for 2D
                rho_delta[yi, xi] += 1.0  # SWAPPED: yi first, then xi
                w_delta[yi, xi, 0] += p_vectors[t, i, 0]  # SWAPPED
                w_delta[yi, xi, 1] += p_vectors[t, i, 1]  # SWAPPED
            
            # Apply Gaussian convolution
            rho[t] = gaussian_filter(rho_delta, sigma=sigmas, mode='nearest')
            p[t, :, :, 0] = gaussian_filter(w_delta[:, :, 0], sigma=sigmas, mode='nearest')
            p[t, :, :, 1] = gaussian_filter(w_delta[:, :, 1], sigma=sigmas, mode='nearest')
            
            # Normalize polarization by density
            rho2 = np.array(rho[t])
            rho2[rho2 < densityThreshold] = np.nan
            p[t, :, :, 0] = p[t, :, :, 0] / rho2 # need to do this to avoid divide by zero errors
            p[t, :, :, 1] = p[t, :, :, 1] / rho2 # need to do this to avoid divide by zero errors

            #Normalize density near edges
            if normalizationThreshold is not None:
                mask = denominators[t] < normalizationThreshold
                normalizedRho[t] = rho[t].copy()
                normalizedRho[t][mask] = np.nan
                normalizedRho[t][~mask] = normalizedRho[t][~mask] / denominators[t][~mask]

        shapeMasks = np.array(shapeMasks)
        self.rho = rho
        self.p = p
        self.normalizedRho = normalizedRho
        self.denominators = denominators
        self.shapeMasks = shapeMasks
        self.grid_x = grid_x
        self.grid_y = grid_y

        return rho, p, normalizedRho, denominators, shapeMasks, grid_x, grid_y
    
    # def run(self, sigma=1.0, N_grid=200, save_data=True, output_folder="data/coarse_grained"):
    #     print("Starting scipy-optimized coarse-graining analysis...")
    #     print(f"Parameters: sigma={sigma}, N_grid={N_grid}")
        
    #     rhos, ps, grid_x, grid_y = self._coarse_grain(sigma=sigma, N_grid=N_grid)
        
    #     print("Coarse-graining complete.")
    #     print(f"Density field shape: {rhos.shape}")
    #     print(f"Polarization field shape: {ps.shape}")
        
    #     if save_data:
    #         self._save_results(rhos, ps, sigma, N_grid, output_folder)
        
    #     return rhos, ps, grid_x, grid_y
    
    def save_results(self, output_folder):
        dict = {
            'specification': 
            """params: is a dictionary containing simulation parameters. One of the parameters is v0 such that the velocity field is v0 times the polarization field.
            coarseGrainingSpecification: is a dictionary containing the coarse graining parameters used. It contains 'sigma' (the standard deviation of the Gaussian kernel used for coarse-graining) in units of pixels and 'N_grid' (the number of grid points along each spatial dimension).
            rhos is a 3D numpy array of shape (n_frames, N_grid, N_grid) representing the coarse-grained density field over time.
            ps is a 4D numpy array of shape (n_frames, N_grid, N_grid, 2) representing the coarse-grained polarization field over time.
            grid_x and grid_y are 1D numpy arrays of length N_grid representing the x and y coordinates of the coarse-graining grid points, respectively.
            shapeMasks is a 3D numpy array of shape (n_frames, N_grid, N_grid) where each point is True if it lies within the shape boundary at that frame, and False otherwise.
            denominators is a 3D numpy array of shape (n_frames, N_grid, N_grid) which is shapeMasks coarse-grained and can be possibly used for correcting fields near the edges of the domain.
            normalizedRho: rhos divided by denominators to correct for edge effects, with values set to NaN where denominators is below a certain threshold.
            """,
            'params': self.params,
            'coarseGrainingSpecification': self.coarseGrainingSpecification,
            'grid_x': self.grid_x,
            'grid_y': self.grid_y
        }

        # sigma = self.coarseGrainingSpecification['sigma']
        # N_grid = self.coarseGrainingSpecification['N_grid']

        # which = self.coarseGrainingSpecification['whichSimulation']
        # self.folder = Path(output_folder) / f"{which[-5:]}_sigma_{sigma}_N_{N_grid}"
        # self.folder.mkdir(parents=True, exist_ok=True)
        self.folder = Path(f'{output_folder}/seed_{self.coarseGrainingSpecification["seedNumber"]}')
        createFolder(self.folder)

        with open(self.folder / "description.pkl", 'wb') as f:
            pickle.dump(dict, f)
        
        np.save(self.folder / "rhos.npy", self.rho)
        np.save(self.folder / "ps.npy", self.p)
        np.save(self.folder / "normalizedRho.npy", self.normalizedRho)
        np.save(self.folder / "denominators.npy", self.denominators)
        np.save(self.folder / "shapes.npy", self.shapes)
        
        print(f"Data saved to {self.folder}")
    