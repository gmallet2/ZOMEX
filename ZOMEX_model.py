import numpy as np
from matplotlib import pyplot as plt
from petitRADTRANS.radtrans import Radtrans
from petitRADTRANS.physics import temperature_profile_function_guillot_global
from ZOMEX_FM import ZOMEXFM

G = 6.67430e-11
M_JUP = 1.89813e27
R_JUP_KMS = 69911
R_SUN_KMS= 695700

def calculate_gravity(M_p,R_p_m) : 
    """
    calculate gravity in cm and seconds
    Inputs : 
        -> M_p : mass of the planet (in kg)
        -> R_p_m : radius of the planet (in meter)
    """
    return G*M_p/R_p_m**2 * 100
def T_eq_from_T_star(T_star,a) : 
    """
    calculate temperature of equilibrium from temperature of the star (Kelvin), and distance to the star (unit : radius_of_star)
    """
    return T_star*np.sqrt(1/(2*a))

class Model:
    def __init__(self, d_param):
        """
        Initialize the atmospheric model.
        d_param keys:
            p_min_log       : minimum log pressure [bar]
            p_max_log       : maximum log pressure [bar]
            n_pressures     : number of pressure layers
            wl_boundaries   : wavelength boundaries [micron]
            line_species    : opacity species
            continuum       : continuum opacity contributors
            opacity_mode    : 'lbl' or 'c-k'
            gravity         : surface gravity [cm/s2]
        """
        self.d_param = d_param
        self.pressures = np.logspace(self.d_param["p_min_log"],self.d_param["p_max_log"],self.d_param["n_pressures"])
        self.n_layers = len(self.pressures)
        self.gravity = self.d_param["gravity"]
        self.atmosphere = Radtrans(line_species=d_param["line_species"],pressures=self.pressures,rayleigh_species=["H2", "He"],
            gas_continuum_contributors=["H2-H2", "H2-He"],wavelength_boundaries=d_param["wl_boundaries"],line_opacity_mode="lbl",line_by_line_opacity_sampling=4)

        self.temperature = None
        self.mass_fractions = None
        self.mean_molar_masses = None
        self.wavelength = None
        self.flux = None
        self.meta={}

    def PT(self,pt="guillot",T_eq=2000.,T_int=300.,kappa_IR=0.01,gamma=0.4,temperature=None):
        """
        Calculate the temperature-pressure profile.
        Parameters
        ----------
        pt : str 'guillot' or 'isothermal'
        T_eq : float Equilibrium temperature [K]
        T_int : float Intrinsic temperature [K]
        kappa_IR : float Infrared mean opacity [cm2/g]
        gamma : float Ratio between visible and infrared opacity
        temperature : float Temperature for isothermal profile [K]
        """
        self.meta["pt"]=pt
        # Convert pressure to bar
        pressures_bar = self.atmosphere.pressures*1e-6
        if pt == "guillot":
            self.temperature = temperature_profile_function_guillot_global(
                    pressures=pressures_bar,
                    infrared_mean_opacity=kappa_IR,
                    gamma=gamma,
                    gravities=self.gravity,
                    intrinsic_temperature=T_int,
                    equilibrium_temperature=T_eq)
            self.meta["kappa_IR"]=kappa_IR
            self.meta["gamma"]=gamma
            self.meta["t_int"]=T_int
            self.meta["t_eq"]=T_eq

        elif pt == "isothermal":
            if temperature is None: temperature = T_eq
            self.temperature = np.ones(self.n_layers) * temperature
            self.meta["t_eq"]=temperature

        else: raise ValueError("PT must be 'guillot' or 'isothermal'")

    def composition(self,abundances,mean_molar_mass=2.33):
        """
        Define atmospheric mass fractions.

        Parameters
        ----------
        abundances : dict
            Mass fractions of atmospheric species -> can be a scalar, then it'll have the same fraction at each layer, or it can be an array of size self.n_layers.

        mean_molar_mass : float or array
            Mean molecular mass in atomic mass units.
        """
        self.meta["mmr"]=self.mean_molar_masses
        self.meta["abundances"]=abundances
        if self.temperature is None:raise ValueError("Calculate PT profile before composition.")
        self.mass_fractions = {}
        for species, abundance in abundances.items():
            if np.isscalar(abundance):
                self.mass_fractions[species] = (np.ones(self.n_layers) * abundance)
            else:
                abundance = np.asarray(abundance)
                if len(abundance) != self.n_layers: raise ValueError(f"{species}: abundance array has incorrect size")
                self.mass_fractions[species] = abundance

        if np.isscalar(mean_molar_mass):
            self.mean_molar_masses = (np.ones(self.n_layers) * mean_molar_mass)
        else:
            self.mean_molar_masses = np.asarray(mean_molar_mass)

    def compute_emission_spectrum(self):
        if self.temperature is None:
            raise ValueError("PT profile not defined.")
        if self.mass_fractions is None:
            raise ValueError("Composition not defined.")
        self.wavelength, self.flux, _ = (
            self.atmosphere.calculate_flux(
                temperatures=self.temperature,
                mass_fractions=self.mass_fractions,
                mean_molar_masses=self.mean_molar_masses,
                reference_gravity=self.gravity,
                return_contribution=False
            )
        )
    def build_metadata(self,name=None,description=None) : 
        if description!=None : 
            self.meta["description"]=description
        if name!=None :  self.meta["name"]=name
        self.meta["p_min_log"] = self.d_param["p_min_log"]
        self.meta["p_max_log"] = self.d_param["p_max_log"]
        self.meta["n_layers"] = self.d_param["n_pressures"]
        self.meta["gravity"] = self.d_param["gravity"]
        self.meta["flux_unit"] = "erg.s-1.cm-2.cm-1"
        self.meta["wl_unit"] = "nm"

    def plot_PT(self):
        plt.figure(figsize=(6, 7))
        plt.plot(self.temperature,self.atmosphere.pressures * 1e-6)
        plt.yscale("log")
        plt.gca().invert_yaxis()
        plt.xlabel("Temperature [K]")
        plt.ylabel("Pressure [bar]")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    def plot_spectrum(self):
        plt.figure(figsize=(9, 5))
        plt.plot(self.wavelength*1e7,self.flux)
        plt.xlabel("Wavelength [nm]")
        plt.ylabel("Flux")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    def save_spectrum(self, filename,description=None,name=None):
        self.build_metadata(description=description,name=name)
        if self.flux is None:
            raise ValueError("Calculate spectrum first.")
        ZOMEXFM.save_spectrum(filename,self.wavelength*1e7,self.meta,self.flux)

if __name__=="__main__" : 
    d_param = {
    "p_min_log": -6,
    "p_max_log": 2,
    "n_pressures": 100,
    "wl_boundaries": [0.85, 2.6],
    "line_species": ["12C-16O"],
    "gravity": calculate_gravity(2.1*M_JUP,1.68*R_JUP_KMS*1000)}
    model = Model(d_param)
    model.PT(pt="guillot",T_eq=T_eq_from_T_star(7430,3.69),T_int=300.,kappa_IR=0.01,gamma=0.4)
    model.composition(abundances={"H2": 0.74,"He": 0.24,"12C-16O": 1e-3},mean_molar_mass=2.33)
    model.compute_emission_spectrum()
    model.save_spectrum("test.h5")
    model.plot_PT()
    model.plot_spectrum()