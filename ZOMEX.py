import numpy as np
import matplotlib.pyplot as plt
from ZOMEX_plot import PlotPlanet
import time
import os
for v in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
from scipy.interpolate import PchipInterpolator
from ZOMEX_spec import CreateSpectra
from concurrent.futures import ProcessPoolExecutor, as_completed
import h5py
from ZOMEX_FM import ZOMEXFM
NS = 0
DS = 1
HS = 2

C = 299792.458  #km/s 

class Grid() : 
    """
    This class manages the grid of points on the planet surface, for the Hot Spot Model. Thoses points are such as they are equally separated when seen from the observer, so they will 
    all have the same weight when summing the spectrum coming from all points (just adding a limb darkening effect).
    We use to frames : the classical cartesian frame for calculations, and a quadrature circles frame (using and adapting the idea from Changeat et al. 2021), for creating the points at
    the right places. 
    IMPORTANT : this class is created once for each simulation, and then never changes, from one order to an other or one phase to an other. The only
    change is that it can be used to update phase and computing areas of the other ZOMEX classes at each phase change.
    Inputs : 
        -> N_mu : the number of quadrature frames ; The number of points is ~2 * N_mu^2
        -> alpha : the angle of the Hot Spot, in radians
        -> delta : the angle between the Hot Spot and the substellar point, in radians ;
    """
    def __init__(self, N_mu=100, alpha=np.radians(30),delta=np.radians(30),v_rotation = 5,v_res = 0.1):
        self.alpha = alpha
        self.delta = delta
        radius = np.linspace(0,1,N_mu-1)
        N_beta_max = int(2*np.pi / radius[1])
        N_beta = np.maximum(1,(N_beta_max*radius).astype(int))
        mu = np.repeat(np.sqrt(1-radius**2),N_beta)
        beta = np.concatenate([np.linspace(0,2*np.pi,n, endpoint=False) for n in N_beta])
        self.q_coords=np.column_stack((mu, beta)) 
        print("Number of points in the grid : "+str(self.q_coords.shape[0]))
        self._calculate_cart_coords()

        ###Manages the speed array for further interpolations
        self.R = v_res #Resolution of the velocity array. For SPIRou, 0.1 km.s-1 is very fine.
        self.v_rotation = v_rotation
        self.n = int(np.ceil(2 * self.v_rotation / self.R)) + 1
        self.velocity_grid = np.linspace(-self.v_rotation,self.v_rotation,self.n)
        self.delta_v = self.velocity_grid[1] - self.velocity_grid[0]


    def _calculate_cart_coords(self) : 
        """
        (Internal) Calculate cartesian coordinates (x,y,z) from quadrature circle (mu, beta) coordinates.
        """
        mu = self.q_coords[:,0]
        beta = self.q_coords[:,1]
        r = np.sqrt(1-mu**2)
        self.cart_coords = np.column_stack((mu,r*np.cos(beta),r*np.sin(beta)))

    def classify_points(self,phi) : 
        """
        Classify all the points in their respective area : Hot Spot, Night Side or Day Side. It's possible to adapt this code to add areas !
        the areas of the points are then saved in an array self.areas of the same number of rows as the array of points ;
        Inputs : 
            -> phi : the phase of the planet (obviously, the classification of the points change with the phase of the planet).
        """
        P_HS = np.array([np.cos(np.pi + phi + self.delta),np.sin(np.pi + phi + self.delta),0.0])
        P_N = np.array([np.cos(phi),np.sin(phi),0.0])
        Z_hotspot = np.clip(self.cart_coords @ P_HS,-1,1) >= np.cos(self.alpha)
        Z_nightside = np.clip(self.cart_coords @ P_N,-1,1) >= -1e-12 #>= : the points exactly on the limb belong to the night side at phase 0
        areas = np.where(Z_hotspot,HS,DS)
        areas[Z_nightside] = NS
        return areas

    def compute_speeds(self) : 
        """
        Compute an array of radial speeds at each point, considering rotation of the planet ;
        Input : 
            -> v_max : the max radial speed (speed of rotation to be simple)
        Those speeds are then saved in self.radial_speed, of the same number of rows as the array of points ;
        """
        theta = np.arccos(self.q_coords[:,0])
        self.radial_speeds = self.v_rotation *np.sin(theta) * np.cos(self.q_coords[:,1])

    def compute_limb_darkening(self) : 
        """
        Compute an array of limb darkening coefficients at each point, considering gray case -> maybe more realistic case to be implemented
        Those coefficients are then saved in self.limb_darkening, of the same number of rows as the array of points ;
        """
        self.limb_darkening = 3/5 * (self.q_coords[:,0]+2/3)
        #self.limb_darkening=np.ones_like(self.q_coords[:,0])

    def plot_speeds(self) : 
        """Plot the speeds depending on the position on the planet"""
        _, ax = plt.subplots(figsize=(8, 8))
        sc = ax.scatter(self.cart_coords[:, 1],self.cart_coords[:, 2],c=self.radial_speeds,cmap='coolwarm',s=10)
        plt.colorbar(sc, ax=ax, label='Radial speed'),ax.set_xlabel('y'),ax.set_ylabel('z'),ax.set_aspect('equal')
        plt.show()
    def plot_ld(self) : 
        _, ax = plt.subplots(figsize=(8, 8))
        sc = ax.scatter(self.cart_coords[:, 1],self.cart_coords[:, 2],c=self.limb_darkening,cmap='plasma_r',s=10)
        plt.colorbar(sc, ax=ax, label='Limb darkening'),ax.set_xlabel('y'),ax.set_ylabel('z'),ax.set_aspect('equal')
        plt.show()
    def plot(self,phi) :
        _, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(self.cart_coords[:,1],self.cart_coords[:,2],c = self.classify_points(phi),s=4)
        PlotPlanet.plot_planet(ax,phi,self.delta,self.alpha)
        plt.show()

class ZOMEXEmissionModel() : 
    """
    This class manages to build emission spectrum for the very light and optimized Hot Spot Model. It can, more generally, be adapted for any model 
    with well delimited areas (see the Grid class on how to add new areas) : that's why it's called ZOMEX : ZOnal Modelization of EXoplanets ;
    Inputs : 
        -> N_mu : the number of quadrature frames ; The number of points is ~2 * N_mu^2, so choose it wisely
        -> alpha : the angle of the Hot Spot, in radians
        -> delta : the angle between the Hot Spot and the substellar point, in radians ;
        -> phi : the phase of the planet, in radians : 0° is when the observer sees only the night side ;
        -> v_rotation : the speed of rotation of the planet (km.s-1)
        -> the resolution in speed. Typically, it has to be spaller than the resolution of the spectrum (with SPIRou data, a spectrum has pixel of 2 km.s-1, so v_res = 0.1 is quite safe)
    The total time of calculation is N ~ N_mu**2 * 1/v_res (*n_phases if more than one phase obviously)
    """
    def __init__(self,grid : Grid,phi):

        ###Manages the grid, computation of the velocities and limb darkening etc...
        self.grid = grid
        self.grid.compute_speeds()
        self.update(phi)
        self.grid.compute_limb_darkening()


        self.interpolated = {}
        self.keys = [] #The keys corresponding to each model loaded.
        self.wl = None #The wavelength for calculation : they are the same for each model
        self.models = {} #Dictionnary of all the models loaded. Each item is a np.array() of the data.
        self.shift_arrays = {} 

    def update(self,new_phase) : 
        """
        Update to a new phase -> it calculates the new areas and the new classifications of each point !
        """
        self.phi = new_phase
        self.areas = self.grid.classify_points(self.phi)

    def add_model(self,corr_area,data_model) : 
        """
        Makes the link between an area of the planet (for example Day Side), and the corresponding model, created for example with petitRadtrans.
        Inputs : 
            -> corr_area : the number corresponding to the given area. This same number is used in the Grid Class to classify a point in that area.
            -> data_model : (np.array) : an array with 2 columns, the first one beeing the wavelengths, the second one the data. FOR NOW, IT HAS TO HAVE THE SAME
            WL AS THE OTHER MODELS ALREADY ENTERED IN THE ZOMEX SIMULATION.
        """
        self.models[str(corr_area)] = data_model[:,1]
        if len(self.keys) == 0:
            self.wl = data_model[:,0]
        else:
            if not np.array_equal(self.wl, data_model[:,0]):
                raise ValueError("Wavelength grids are different")
        self.keys.append(str(corr_area))
        self.interpolated[str(corr_area)] = PchipInterpolator(data_model[:,0],data_model[:,1])

    def velocity_weights(self,phases) : 
        """
        For each phase and each area, the weight (limb darkening, normalized on the whole disc) of each velocity bin of the velocity grid.
        Returns an array of shape (n_phases, n_areas, n_velocities). It is small : the phases only act through those weights.
        """
        g = self.grid
        ld = g.limb_darkening/np.sum(g.limb_darkening)
        idx = np.clip(np.rint((g.radial_speeds + g.v_rotation)/g.delta_v).astype(int),0,g.n-1)
        W = np.zeros((len(phases),len(self.keys),g.n))
        for p,phi in enumerate(phases) :
            areas = g.classify_points(phi)
            for k,key in enumerate(self.keys) :
                msk = areas == int(key)
                W[p,k] = np.bincount(idx[msk],weights=ld[msk],minlength=g.n)
        return W

    def run_chunked(self,phases,chunk=20000,out=None) : 
        """
        Computes the spectra of ALL the phases at once, by blocks of wavelength : the memory stays small whatever the number of wavelengths
        (the (n_wl x n_velocities) shifted arrays of shift_models() are never built), and the result is the same as run().
        Inputs : 
            -> phases : array of phases (radians) ;
            -> chunk : number of wavelengths per block (5 000 to 20 000 is a good value) ;
            -> out : array or h5py dataset of shape (n_phases, n_wl), filled block by block. If None, a numpy array is created.
        """
        if np.any(np.diff(self.wl) <= 0) : 
            raise ValueError("The wavelengths must be strictly increasing (remove the duplicates if you concatenate several bands).")
        phases = np.asarray(phases)
        W = self.velocity_weights(phases).reshape(len(phases),-1)   # (n_phases, n_areas*n_velocities)
        D = 1 + self.grid.velocity_grid/C
        n_wl = self.wl.size
        if out is None : 
            out = np.empty((len(phases),n_wl))
        for a in range(0,n_wl,chunk) : 
            b = min(a+chunk,n_wl)
            wl_c = np.clip(self.wl[a:b,None]/D[None,:],self.wl[0],self.wl[-1]) #no extrapolation at both ends
            S = np.concatenate([self.interpolated[k](wl_c) for k in self.keys],axis=1) # (n_c, n_areas*n_velocities)
            out[:,a:b] = W @ S.T
        return out

    def plot_planet(self) : 
        self.grid.plot(self.phi)
    def plot_all_infos(self) : 
        _, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].plot(self.wl,self.models[str(NS)])
        axes[0].plot(self.wl,self.models[str(DS)])
        axes[0].plot(self.wl,self.models[str(HS)])

        axes[0].plot(self.wl,self.final_spectrum)
        axes[0].legend(["Night Side","Day Side","Hot Spot","Final Combination"])
        axes[0].set_title("Spectra")
        axes[0].set_xlabel("Wavelength (nanometer)")
        axes[0].set_ylabel("Flux ($erg.s^{-1}.cm^{-2}.cm^{-1}$)")
        axes[0].grid()
        axes[1].scatter(self.grid.cart_coords[:,1],self.grid.cart_coords[:,2],c = self.grid.classify_points(self.phi),s=4)
        PlotPlanet.plot_planet(axes[1],self.phi,self.grid.delta,self.grid.alpha)
        axes[1].set_title("Planet at phase : "+str(self.phi))
        axes[1].grid()
        plt.tight_layout()
        plt.show()
class ZOMEXEmission() : 
    """
    Computes the emission spectrum of the planet at all the phases, in ONE pass on the whole wavelength range of the models (full spectrum, not order by order).
    The orders are cut afterwards by the data simulator (ZOMEX_DS), which reads only the slice of wavelengths it needs.
    Inputs : 
        -> grid : a Grid object ;
        -> l_phases : array of phases, in radians (0 = transit : the observer sees only the night side) ;
        -> save_file : the .h5 file where the spectra are written block by block (None -> nothing is saved and the arrays are returned) ;
    """
    def __init__(self,grid : Grid,l_phases,save_file=None):
        self.grid = grid
        self.l_phases = np.asarray(l_phases)
        self.save_file = save_file

    def run_simulation(self,model_files,chunk=20000,dtype="float64",phases_to_plot=[]) : 
        """
        Inputs : 
            -> model_files : dictionary {area : file}, for example {NS:"NS.npy",DS:"DS.npy",HS:"HS.npy"}. Each file is a 2 columns spectrum (wl in nm, flux) on the SAME wavelength grid
            for all the areas. .npy files load faster than text files.
            -> chunk : number of wavelengths processed at a time (memory vs speed) ;
            -> dtype : type of the spectra in the output file ("float32" halves its size) ;
            -> phases_to_plot : indices of the phases to plot at the end (planet map + spectra).
        Returns (wl, flux) if save_file is None, else None.
        """
        model = ZOMEXEmissionModel(self.grid,phi=0.0)
        for area,path in model_files.items() : 
            model.add_model(area,CreateSpectra.load(path))
        print("Spectrum of "+str(model.wl.size)+" wavelengths, "+str(len(self.l_phases))+" phases")
        if self.save_file is None : 
            flux = model.run_chunked(self.l_phases,chunk=chunk)
        else : 
            ZOMEXFM.create_full(self.save_file,self.l_phases,model.wl,chunk=chunk,dtype=dtype)
            with h5py.File(self.save_file,"a") as f : 
                model.run_chunked(self.l_phases,chunk=chunk,out=f["full/flux"])
        for j in phases_to_plot : 
            if self.save_file is None : row = flux[j]
            else : 
                with h5py.File(self.save_file,"r") as f : row = f["full/flux"][j]
            model.update(self.l_phases[j])
            model.final_spectrum = np.asarray(row,dtype=float)
            model.plot_all_infos()
        if self.save_file is None : 
            return model.wl,flux

if __name__ == "__main__" : 

    grid = Grid(N_mu=100,alpha=np.radians(30),delta=np.radians(30),v_rotation=5)
    t0 = time.time()
    phases = np.linspace(0,2*np.pi,100)
    A = ZOMEXEmission(grid,phases,save_file="HD209_full.h5")
    A.run_simulation({NS:"./models/HD_209_CO/NS_CO.npy",
                      DS:"./models/HD_209_CO/DS_CO.npy",
                      HS:"./models/HD_209_CO/HS_CO.npy"},chunk=20000,dtype="float64")
    print(time.time()-t0)