"""
Author : Grégoire Mallet
Creation : 22/12/2026
Code for creating models of exoplanet (emission or transmission), options to make broadening, adding winds etc...
Used for simple creation of exoplanets, and for templates for correlation and multinest (see ATMOSPHERIX pipeline : Klein et al. 2024)
"""
import numpy as np
from petitRADTRANS.radtrans import Radtrans
from petitRADTRANS.physics import temperature_profile_function_guillot_global
import json
from scipy.ndimage import rank_filter
import convolve as conv
#cgs constants : the spectra of ZOMEX are in erg.s-1.cm-2.cm-1
H_PLANCK = 6.62607015e-27
C_CGS = 2.99792458e10
K_BOLTZMANN = 1.380649e-16
C_KMS=299792.458
G = 6.67430e-11
M_JUP = 1.89813e27
R_JUP_KMS = 69911
R_SUN_KMS= 695700

def planck(wl_nm, T):
    """Planck function B_lambda, input in nanometer and kelvin, output in erg.s-1.cm-2.cm-1.sr-1 (same units as the ZOMEX spectra)."""
    wl = np.asarray(wl_nm)*1e-7                                     #nm -> cm
    return 2*H_PLANCK*C_CGS**2/wl**5/np.expm1(H_PLANCK*C_CGS/(wl*K_BOLTZMANN*T))


def contrast_ratio(flux, wl_nm, rp_over_rs, Ts):
    """Planet/star flux ratio. flux : surface flux of the planet (erg.s-1.cm-2.cm-1) ; the stellar surface flux is pi*B(Ts)."""
    return flux*rp_over_rs**2/(np.pi*planck(wl_nm, Ts))


def running_percentile(flux, percentile, size):
    """Percentile of a sliding window of `size` points, with the linear interpolation between ranks of np.percentile (scipy's percentile_filter does not interpolate)."""
    pos = percentile/100*(size - 1)
    lo = int(np.floor(pos))
    frac = pos - lo
    low = rank_filter(flux, lo, size=size, mode="nearest")
    if frac == 0:
        return low
    return (1-frac)*low + frac*rank_filter(flux, lo + 1, size=size, mode="nearest")


def normalize(wl, flux, nf=501):
    """
    Subtracts the continuum, estimated as the 0.5th percentile of a sliding window of nf points. The nf//2 points at both ends,
    where the window is not entirely inside the spectrum, are removed.
    """
    h = (nf - 1)//2
    continuum = running_percentile(flux, 0.5, nf)
    return wl[h:len(wl)-h], (flux - continuum)[h:len(wl)-h]




def calculate_gravity(M_p,R_p) : 
    """
    calculate gravity in cm and seconds, from mass of the planet (in jupiter masses) and radius of the planet (in jupiter radius)
    """
    return G*(M_p*M_JUP)/(R_p*R_JUP_KMS*1000)**2 * 100


class Model:
    def __init__(self,d_param,d_planet_params,mode_templates=False,l_orders=None,f_orders_spirou=None):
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
        """
        self.mode_template=mode_templates
        self.planet_params = d_planet_params
        self.d_param = d_param

        self.pressures = np.logspace(self.d_param["p_min_log"],self.d_param["p_max_log"],self.d_param["n_pressures"])
        self.n_layers = len(self.pressures)
        self.gravity = calculate_gravity(self.planet_params["M_p"],self.planet_params["R_p"])


        self.orders=l_orders
        self.atmospheres = []
        self.atmosphere=None
        self.fluxs = []
        self.wls = []
        self.flux=None
        self.wl = None

        if mode_templates :
            with open(f_orders_spirou,"r") as f : 
                orders_spirou = np.array(np.loadtxt(f))
                for i in self.orders :
                    index = np.where(int(i) == int(orders_spirou[:,0]))[0]
                    boundaries = [orders_spirou[index][1]*0.995,orders_spirou[index][2]*1.005]
                    self.atmospheres.append(Radtrans(line_species=d_param["line_species"],pressures=self.pressures,rayleigh_species=["H2", "He"],
                        gas_continuum_contributors=["H2-H2", "H2-He"],wavelength_boundaries=boundaries,line_opacity_mode="lbl",line_by_line_opacity_sampling=4))
        else : 
            self.atmosphere = Radtrans(line_species=d_param["line_species"],pressures=self.pressures,rayleigh_species=["H2", "He"],
                        gas_continuum_contributors=["H2-H2", "H2-He"],wavelength_boundaries=self.d_param["wl_boundaries"],line_opacity_mode="lbl",line_by_line_opacity_sampling=4)
        
        self.temperature = None
        self.mass_fractions = None
        self.mean_molar_masses = None
        self.wavelength = None
        self.flux = None
        self.meta={}

    def T_eq_from_T_star(self) : 
        """
        calculate temperature of equilibrium from temperature of the star (Kelvin), and distance to the star (unit : radius_of_star)
        """
        return self.planet_params["T_s"]*np.sqrt(1/(2*self.planet_params["a"]))
    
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
        self.wl = []
        self.flux = []
        if self.mode_template : 
            for i in self.atmospheres : 
                wavelength, flux, _ = (
                    i.calculate_flux(
                        temperatures=self.temperature,
                        mass_fractions=self.mass_fractions,
                        mean_molar_masses=self.mean_molar_masses,
                        reference_gravity=self.gravity,
                        return_contribution=False
                    ))
                self.wls.append(wavelength)
                self.fluxs.append(flux)
        else : 
            self.wl,self.flux,_ = self.atmosphere.calculate_flux(
                                    temperatures=self.temperature,
                                    mass_fractions=self.mass_fractions,
                                    mean_molar_masses=self.mean_molar_masses,
                                    reference_gravity=self.gravity,
                                    return_contribution=False)
            
    def _broaden(self, flux, wl, broadening,norm, nf, margin, vrot_kms) :
        """Returns (wl, template) or a string explaining why the order is skipped."""
        flux = contrast_ratio(flux,wl,self.rp_over_rs, self.Ts)
        if broadening :
            flux = conv.broaden(wl,flux,sigma_kms=self.sigma_kms, vrot_kms=vrot_kms, kind="emission")
        if norm :
            wl,flux = normalize(wl,flux,nf)
        return wl, flux

    def broaden(self, norm=True, broadening=True, nf=501, margin=0.005, vrot_kms=0.0) :
        """
        Inputs :
            -> norm : subtract the continuum (see normalize) ;
            -> broadening : broaden by the instrument (and by the rotation if vrot_kms > 0) ;
            -> nf : size (in points) of the window of the continuum ;
            -> margin : the model is cut at [lmin*(1-margin), lmax*(1+margin)] before broadening and normalizing, so that the edge effects do not reach the order ;
            -> vrot_kms : rotation velocity of the planet. 0 : only the instrument (the ZOMEX models already contain the rotation of the planet) ;
            -> orders : list of order numbers (default : all the orders of the file).
        """
        if self.mode_template:  
            wl,flux=[],[]
            for order in self.orders :
                wl_order,flux_order = self._broaden(self.fluxs[order], self.wls[order], broadening, norm,nf, margin, vrot_kms)
                wl.append(wl_order)
                flux.append(flux_order)
        else : 
            wl,flux = self._broaden(self.flux,self.wl,broadening,norm,nf,margin,vrot_kms)
        return wl,flux,self.orders #list of wl arrays for each order, of flux for each order, of orders numbers.

    #def shift(self,phases) : 
        #appel à model_interpolate.py
class TemplateModel(Model) : 
    def __init__(self, d_params,d_planet_params,f_orders_spirou,l_orders="all"):
        super().__init__(d_params, d_planet_params, l_orders=l_orders,mode_templates=True,f_orders_spirou=f_orders_spirou)
    def compute_template(self) : 
        self.PT(pt="guillot",T_eq=model.T_eq_from_T_star(),T_int=300.,kappa_IR=0.01,gamma=0.4)
        self.composition(abundances={"H2": 0.74,"He": 0.24,"12C-16O": 1e-3},mean_molar_mass=2.33)
        self.compute_emission_spectrum()
        return self.broaden()
class NormalModel(Model) : 
    def __init__(self, d_params, f_planet_params):
        with open(f_planet_params,"r") as f : 
            d_planet_params = json.load(f)
            needed = ["R_p","T_s","M_p","a","R_s"]
            if not all(keys in self.planet_params for keys in needed) :
                missing = [key for key in needed if key not in self.planet_params]
                raise KeyError("Some keys are missing in the .json dictionnary for parameters of the planet : "+str(missing))
        super().__init__(d_params, d_planet_params, mode_templates=False)


if __name__=="__main__" : 
    d_param = {
    "p_min_log": -6,
    "p_max_log": 2,
    "n_pressures": 100,
    "wl_boundaries": [0.85, 2.6],
    "line_species": ["12C-16O"]}
    model = Model(d_param,"D:/IRAP/Doctorat/data/WASP33/params.json")
    model.PT(pt="guillot",T_eq=model.T_eq_from_T_star(),T_int=300.,kappa_IR=0.01,gamma=0.4)
    model.composition(abundances={"H2": 0.74,"He": 0.24,"12C-16O": 1e-3},mean_molar_mass=2.33)
    model.compute_emission_spectrum()
    model.prepare(["31","32"])
