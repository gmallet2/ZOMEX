"""
Creates the cross-correlation templates (one text file per order) from a ZOMEX spectrum of ONE area, to be used by ATMOSPHERIX (Klein et al. 2024).
Inspired by create_templates.py from ATMOSPHERIX.

For each order, the planet spectrum is :
    1. divided by the stellar blackbody to get the planet/star flux ratio    Fp/Fs = (Rp/Rs)^2 * Fp / (pi*B(Ts)),
    2. broadened by the instrument (and, if you want, by the rotation of the planet) : see convolve_templates.py,
    3. normalized : the continuum (low percentile of a sliding window) is subtracted, so only the lines remain.
A file templates_metadata.json, with all the parameters and the orders which were skipped (and why), is written next to the templates.
"""
import numpy as np
from pathlib import Path
from scipy.ndimage import rank_filter
import convolve_templates as conv
from ZOMEX_FM import ZOMEXFM
import json
#cgs constants : the spectra of ZOMEX are in erg.s-1.cm-2.cm-1
H_PLANCK = 6.62607015e-27
C_CGS = 2.99792458e10
K_BOLTZMANN = 1.380649e-16
C_KMS=299792.458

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


class Template() :
    """
    Inputs :
        -> f_model : .h5 file of ONE area (a petitRADTRANS spectrum saved with ZOMEXFM.save_spectrum), wavelengths in nm ;
        -> f_orders : text file of the orders (order number, lambda_min, lambda_max, ...) ;
        -> out_dir : directory of the templates (created if needed) ;
        -> Ts : temperature of the star (K), for the blackbody of the planet/star ratio. Taken from OrbitalParameters.Ts if it exists ;
        -> Rp, Rs : planet and star radii (any unit, only the ratio is used). By default, the ones of OrbitalParameters ;
        -> sigma_kms : standard deviation of the instrumental profile (km/s). By default, the one of DataSimulationParameters (so the templates and the simulated data match) ;
    """
    def __init__(self, f_model, f_orders, out_dir, f_params_planet,Ts=4000, Rp=None, Rs=None, resolution=115000, type_template="emission") :
        if type_template != "emission" :
            raise NotImplementedError("Only the emission templates are implemented.")
        self.f_model = Path(f_model)
        self.wl, self.flux = ZOMEXFM.load_spectrum(f_model)
        self.meta=ZOMEXFM.load_metadata(f_model)
        print(self.meta)
        with open(f_params_planet,"r") as f : 
            self.params_planet = json.load(f)
            needed = ["R_p","T_s","M_p","a"]
            if not all(keys in self.planet_params for keys in needed) :
                missing = [key for key in needed if key not in self.planet_params]
                raise KeyError("Some keys are missing in the .json dictionnary for parameters of the planet : "+str(missing))
        if self.flux.ndim != 1 :
            raise NotImplementedError("The model must be the spectrum of ONE area (1D flux), not a multi-phase spectrum.")
        try : 
            self.model_metadata = ZOMEXFM.load_metadata(f_model)
        except Exception : 
            self.model_metadata = {}
        self.orders = np.loadtxt(f_orders, ndmin=2)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.Ts = Ts 
        self.rp_over_rs = Rp/Rs
        self.sigma_kms = C_KMS/resolution/(2*np.sqrt(2*np.log(2)))

    def _template_one_order(self, order, norm, broadening, nf, margin, vrot_kms) :
        """Returns (wl, template) or a string explaining why the order is skipped."""
        lmin,lmax = order[1],order[2]
        m=(self.wl> lmin*(1-margin)) & (self.wl < lmax*(1+margin))
        wl = self.wl[m]
        flux = contrast_ratio(self.flux[m],wl,self.rp_over_rs, self.Ts)
        if broadening :
            flux = conv.broaden(wl,flux,sigma_kms=self.sigma_kms, vrot_kms=vrot_kms, kind="emission")
        if norm :
            wl,flux = normalize(wl,flux,nf)
        return wl, flux

    def create_template(self, norm=True, broadening=True, nf=501, margin=0.01, vrot_kms=0.0, orders=None) :
        """
        Inputs :
            -> norm : subtract the continuum (see normalize) ;
            -> broadening : broaden by the instrument (and by the rotation if vrot_kms > 0) ;
            -> nf : size (in points) of the window of the continuum ;
            -> margin : the model is cut at [lmin*(1-margin), lmax*(1+margin)] before broadening and normalizing, so that the edge effects do not reach the order ;
            -> vrot_kms : rotation velocity of the planet. 0 : only the instrument (the ZOMEX models already contain the rotation of the planet) ;
            -> orders : list of order numbers (default : all the orders of the file).
        """
        rows = self.orders if orders is None else self.orders[np.isin(self.orders[:, 0], orders)]
        for order in rows :
            n = int(order[0])
            res = self._template_one_order(order, norm, broadening, nf, margin, vrot_kms)
            np.savetxt(self.out_dir/("template"+str(n)+".txt"), np.column_stack(res))
        print("Templates written in "+str(self.out_dir))

if __name__ == "__main__" : 
    Rp       = 1.679*69911 #Planet radius  [km]
    Rs       = 1.509*695700  #Stellar radius [km] 
    #Example : templates of the day side of the planet, with the star of the simulation (Ts : adapt it !)
    T = Template("D:/IRAP/Doctorat/data/WASP33/models/WASP33_H2O.h5", 
                 "D:/IRAP/Doctorat/data/spirou/orders_spirou.dat", 
                 "D:/IRAP/Doctorat/data/WASP33/models/templates_WASP33_H2O/", Ts=7430.,Rp=Rp,Rs=Rs)
    T.create_template()