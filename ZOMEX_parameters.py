import numpy as np
from scipy.ndimage import gaussian_filter1d
class Directions() : 
    data_dir = "./data/"
    file_star_spec = "lte05000-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits"
    file_star_wl = "WAVE_PHOENIX-ACES-AGSS-COND-2011.fits"
    file_planet = "HD189_SPIRou.pkl"
    tellurics_file = "tellurics_ESO.txt"
    orders_file = "orders_spirou.dat"

    save_file = "test.pkl"

class OrbitalParameters() : 
    T0       =  2456107.85507       #Mid-transit time [BJD]
    Porb     = 1.809886                    #Orbital period [d]
    Rp       = 127937.13 #Planet radius  [km]
    Rs       = 1316082.6  #Stellar radius [km] 
    Ks        = 0.12    # RV semi-amplitude of the star orbital motion due to planet [km/s]
    Kp        = 130.4  # RV semi-aplitude of the planet
    V_inj     = 0.0   # injected Doppler shift of the model
    V0        = -1.08   #Stellar systemic velocity [km/s]

class DataSimulationParameters() : 
    ############ Spectral resolution parameters #######
    resolution = 115000
    c0 = 299792.458
    sigma = c0/resolution/(2*np.sqrt(2*np.log(2)))
    pixel_size = c0/resolution/2
    npixel = 10
    pixel_array = np.linspace(-pixel_size/2,pixel_size/2,npixel) # Window for integrating over a SPIRou pixel [km/s] -- Velocity bins of 2.28 km/s (Donati+2020b)
    ##################################################

    ############# Signal to noise parameters #########
    SN_scaling = 10
    consider_flux_variations = True
    consider_blaze = True
    ##################################################

    ############# Consider tellurics ? #########
    consider_tellurics = True
    ##################################################


class Tools() : 
    @classmethod
    def get_rvs(_,phase,k):
        """
        --> Inputs:     - t:   Time vector
                        - k:   Semi-amplitude of the planet-induced RV signal on the host star
                        - p:   Planet orbital period
                        - t0:  Planet mid-transit time
        --> Outputs:    - Planet-induced RV signature for the input time values 
        """
        return - k*np.sin(2.*np.pi*phase)
    @classmethod
    def rvp(_,phase,k,v):
        """
        --> Inputs:     - phase: Planet orbital phase (T-T_obs)/Porb
                        - k:     Semi-amplitude of the planet RV
                        - v:     Planet RV at mid-transit

        --> Outputs:    - Planet RV for the input orbital phases
        """
        return k*np.sin(2.*np.pi*phase)+v

    @staticmethod
    def broaden_log(flux,resolution_grid,sigma_kms,c0_kms, axis=-1):
        """
        Gaussian convolution, for braodening, at constant speed, with a regular grid, such as
        (wl_{k+1} = wl_k*(1+1/resolution_grid)). flux can be 1D or 2D (phases x wl).
        """
        step=np.log1p(1.0/resolution_grid)
        return gaussian_filter1d(flux,(sigma_kms/c0_kms)/step,axis=axis,mode="nearest", truncate=6.0)
    @staticmethod
    def display_metadata(d_metadata) : 
        for key, value in d_metadata.items():
            print(key +" : "+str(value))