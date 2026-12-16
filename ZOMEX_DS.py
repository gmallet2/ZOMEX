#ZOMEX data simulator
#Inspired by ANDES Dynamic simulator from Florian Debras

import numpy as np
from scipy.interpolate import PchipInterpolator,CubicSpline
from astropy.io import fits
from ZOMEX_FM import ZOMEXFM
import pickle
import json
import matplotlib.pyplot as plt
from ZOMEX_parameters import DataSimulationParameters as DS
from ZOMEX_parameters import Tools,Directions
DATA_DIR="D:/IRAP/Doctorat/data/"
class ZOMEXDS() : 
    """
    This is the Data Simulator for ZOMEX. It uses a ZOMEX-genereted planet (saved in a .h5 file, FULL-SPECTRUM layout : see ZOMEXFM), and simulates observed data, with a spectrometer,
    such as SPIRou. For so, it 
        1 - uses features from an other simulation, from SPIRou, such as the WASP33.pkl : it gets the berv, noise, blaze ans other from this simulation to create
        realist berv, noise, blaze data...
        2 - Loads a stellar spectra, from PHOENIX data for example.
        3 - Loads tellurics (absorption from water)
        4 - Then, for each observed order (range of wavelength), it reads ONLY the slice of the planet spectrum it needs in the .h5 file, and adds all the different effects : adding the star, performing the 
        right shifts depending on the orbital parameters, then make normalizations, blaze,telluric,noise, broadening.
        5 - Finally it saves the whole simulated spectrum in a .pkl file, in the same format as the one needed in ATMOSPHERIX data processing pipeline (Klein et al. 2024)

    The orders which are not covered by the planet spectrum (or absent from the features file) are skipped, with a message.
    """
    def __init__(self,f_orders,f_planet,f_params_planet,emission_or_transit = "emission"):
        self.f_planet = f_planet
        self.emission_or_transit = emission_or_transit
        self.orders = np.loadtxt(f_orders,ndmin=2)  #SPIRou order wavelength
        self.phases = ZOMEXFM.load_phases(self.f_planet)
        with open(f_params_planet,"r") as f : 
            d_param =  json.load(f)
            needed = ["V_sys", "R_p", "R_s","K_s","K_p","T_0","P_orb"]
            if all(keys in d_param for keys in needed) :
                self.params_planet=d_param
            else:
                missing = [key for key in needed if key not in d_param]
                raise KeyError("Some keys are missing in the .json dictionnary for parameters of the system : "+str(missing))
        print(self.params_planet)
        self.metadata = ZOMEXFM.load_metadata(self.f_planet)
        self.n_obs = len(self.phases)

    def load_star(self,f_star_wl,f_star_data) :
        """
        Load and interpolate star from files. We usually use PHOENIX spectras : 
        UNITS HAVE TO BE IN erg.s-1.cm-2.cm-1 ! For WL, standard PHOENIX wl are in angstrom.
        """ 
        with fits.open(f_star_data) as star_spec_read, fits.open(f_star_wl) as star_wl_read : #stellar spectra and wavelength
            self.star_interp = PchipInterpolator(np.array(star_wl_read[0].data), np.array(star_spec_read[0].data))

    def features(self,f_features,plot=False) : 
        """
        Load berv and co from a .pkl planet file of an other existing planet, and then adapt them to our phase !!! 
        """
        with open(f_features,'rb') as specfile:
            self.orders_spirou,self.wl_spirou,I_spirou,self.blaze_spirou,tellurics_spirou,T_obs_spirou,phase_spirou,\
            window_spirou,berv_spirou,vstar_spirou,airmass_spirou,self.SN_spirou = pickle.load(specfile)
        ph_s = np.unwrap(np.asarray(phase_spirou)*2*np.pi)/(2*np.pi)
        idx = np.argsort(ph_s)  #In case it's not sorted yet -> won't normally happen...
        ph_s,air_s,berv_s = ph_s[idx], np.asarray(airmass_spirou)[idx], np.asarray(berv_spirou)[idx]
        # 2. Étirement affine : [ph_s.min(), ph_s.max()] -> [phases.min(), phases.max()]
        pmin, pmax = self.phases.min(), self.phases.max()
        ph_s_stretched = pmin + (ph_s-ph_s[0])/(ph_s[-1]-ph_s[0])*(pmax-pmin)
        self.airmass = np.interp(self.phases, ph_s_stretched, air_s)
        self.berv    = np.interp(self.phases, ph_s_stretched, berv_s)

        #Planet induced RV
        self.Vs = Tools.get_rvs(self.phases,self.params_planet["K_s"])
        self.Vc = self.params_planet["V_sys"] + self.Vs - self.berv  #Geocentric-to-barycentric correction of the system (Vs -> V star) velocity

        #Compute planet RV
        self.Vp = Tools.rvp(self.phases,self.params_planet["K_p"],0.0)

        if plot : 
            plt.scatter(phase_spirou,airmass_spirou)
            plt.scatter(self.phases,self.airmass,s=3)
            plt.show()

    def load_tellurics(self,f_tellurics) : 
        """
        Load and interpolate tellurics from a file f_tellurics
        """
        tellurics_tot = np.loadtxt(f_tellurics)
        self.tellurics_interp = PchipInterpolator(tellurics_tot[:,0],  tellurics_tot[:,1])

    def _planet_slice(self,wl_min,wl_max) : 
        """
        Reads in the planet .h5 file only the wavelengths in [wl_min,wl_max], for all the phases (one read per order, a few MB).
        UNITS HAVE TO BE IN erg.s-1.cm-2.cm-1, but it's normally done with ZOMEX-generated .h5 planet files.
        Returns wl (n,) and flux (n_phases,n). Raises a ValueError if the planet spectrum does not cover the range : no silent extrapolation.
        """
        wl,flux = ZOMEXFM.load_spectrum(self.f_planet,wl_min,wl_max)
        if wl[0] > wl_min or wl[-1] < wl_max : 
            raise ValueError("planet spectrum covers "+str(round(wl[0],2))+"-"+str(round(wl[-1],2))+" nm, but "+str(round(wl_min,2))+"-"+str(round(wl_max,2))+" nm is needed (Doppler shifts included)")
        return wl,flux
    
    def _build_wl(self,wl_min,wl_max,resolution) : 
        """
        Build an array of wavelength between 2 lambdas, at a given resolution
        """
        l_wl = [wl_min]
        wl_next = l_wl[0]
        while wl_next <= wl_max:
            wl_next += wl_next/resolution
            l_wl.append(wl_next)
        return np.array(l_wl)
    
    def _create_spectrum_at_phase(self,phase,wl,wl_pl,flux_pl) : 
        contrast_boost = 1
        star_data = self.star_interp(wl*10*(1-self.Vc[phase]/DS.c0))#shifting star + 10 because star wl is in Angström
        planet_interp = PchipInterpolator(wl_pl,flux_pl[phase],extrapolate=False)#Interpolating planet (slice of this order only)
        pl = np.nan_to_num(planet_interp(wl*(1-(self.Vc[phase]+self.Vp[phase])/DS.c0))) #Shifing planet
        flux = star_data +contrast_boost*(self.params_planet["R_p"]/self.params_planet["R_s"])**2*pl#Adding planet to star
        flux/=np.max(flux)#Normalization
        if DS.consider_tellurics: flux = flux*self.tell_high**self.airmass[phase]#Adding tellurics
        return flux
    def _run_one_order(self,order) : #Order : [31.0,lambda_min,lambda_max,lambda_median]
        """
        This task processes the data simulation for one given order (at all phases) ;
        Inputs : 
            -> order : the order features : [31.0,lambda_min,lambda_max,lambda_median] ;
        """
        found = np.where(self.orders_spirou==int(order[0]))[0] #Indice of the order in SPIRou's loaded data
        if len(found) == 0 : 
            raise ValueError("order not in the features file (no blaze / noise / S/N for it)")
        indice_order = found[0]
        lmin = order[1]
        lmax = order[2]

        margin = 0.003
        wl_order_high = self._build_wl(lmin*(1-margin),(1+margin)*lmax,DS.resolution*5)

        ### Slice of the planet spectrum for this order : the range of the high resolution grid, enlarged by the biggest Doppler shift
        v_max = np.max(np.abs(self.Vc+self.Vp))
        wl_pl,flux_pl = self._planet_slice(wl_order_high[0]*(1-v_max/DS.c0),wl_order_high[-1]*(1+v_max/DS.c0))

        data_order_high = np.zeros((self.n_obs,len(wl_order_high)))
        ### calculate oversampled tellurics
        if DS.consider_tellurics: self.tell_high = self.tellurics_interp(wl_order_high).clip(min=0) ### ensure that there are no negative values
        ### Then we create the final wavelength range for our data, at the given resolution
        ### We do as in SPIRou : the pixel size is half the resolution
        wl_order = self._build_wl(lmin,lmax,2*DS.resolution)
        self.tell_fin = np.ones_like(wl_order)
        if DS.consider_tellurics: self.tell_fin = self.tellurics_interp(wl_order).clip(min=0)
        data_order = np.zeros((self.n_obs,len(wl_order)))
        SN_order = np.zeros((self.n_obs))

        ### We prepare the noise map at the given SNR
        noise_order = np.zeros(data_order.shape)
        for i in range(self.n_obs):
            noise_order[i] = np.random.normal(scale=1./np.mean(self.SN_spirou[indice_order])/DS.SN_scaling,size=np.shape(data_order)[1])
            
        ### IF we want blaze, we interpolate the SPIRou blaze and add it to the noise
        blaze_order = np.ones_like(wl_order)
        if DS.consider_blaze:
            blaze_interp = CubicSpline(self.wl_spirou[indice_order], self.blaze_spirou[indice_order][0])
            blaze_order = blaze_interp(wl_order)
            blaze_and_noise_order = 1+(noise_order)*np.max(np.sqrt(blaze_order))/np.sqrt(blaze_order)

        for i in range(self.n_obs):
            data_order_high[i] = self._create_spectrum_at_phase(i,wl_order_high,wl_pl,flux_pl)
        
        broadened_data = Tools.broaden_log(data_order_high, DS.resolution*5, DS.sigma, DS.c0, axis=1) #Broadening of all the phases at the same time

        #Vectorized integration over a pixel of the instrument ;
        pixel_data = CubicSpline(wl_order_high, broadened_data, axis=1)
        wl_pix = wl_order[None,:]/(1.+np.asarray(DS.pixel_array)[:,None]/DS.c0)
        data_order = pixel_data(wl_pix).mean(axis=1)

        mid = int(len(wl_order)/2)
        if DS.consider_blaze:
            data_order*= blaze_and_noise_order
            SN_order =1./ np.std(blaze_and_noise_order[:,mid-int(mid/4):mid+int(mid/4)],axis=1)
        else:
            data_order *= 1+noise_order
            SN_order = 1./np.std(noise_order[:,mid-int(mid/4):mid+int(mid/4)],axis=1)
        return (data_order,wl_order,SN_order,np.tile(blaze_order,(self.n_obs,1)),(np.tile(self.tell_fin,(self.n_obs,1)).T**self.airmass).T)   
    
    def run(self,l_orders="all",f_save = "HD189_CO_DS.pkl",plot=False) :
        """
        Inputs : 
            -> l_orders : "all" or a list of order numbers (for example [31,32]) ;
            -> f_save : name of the output .pkl file (in Directions.data_dir) ;
            -> plot : plot the first spectrum of each order at the end ;
        The orders which are not in the features file or not covered by the planet spectrum are skipped.
        """
        wl = []
        data = []
        SN = []
        blaze = []
        tellurics = []
        orders_final = []
        rows = self.orders if l_orders == "all" else self.orders[np.isin(self.orders[:,0],l_orders)]
        for i in rows : 
            n = int(i[0])
            print("Running for order : "+str(n))
            try :
                data_order,wl_order,SN_order,blaze_order,tell_order = self._run_one_order(i)
            except (KeyError,IndexError,ValueError) as e : 
                print("Order "+str(n)+" skipped : "+str(e))
                continue
            ### Store the data
            orders_final.append(n)
            data.append(data_order)
            wl.append(wl_order)
            SN.append(SN_order)
            blaze.append(blaze_order) 
            ### To be consistent with SPIRou fits file we do this but it can be changed
            tellurics.append(tell_order)
            if plot : plt.plot(wl_order,data_order[0])
        if plot : plt.show()
        if len(orders_final) == 0 : 
            raise RuntimeError("No order could be simulated : check the wavelength range of the planet file.")
        window = np.ones_like(self.phases)

        T_obs = self.params_planet["T_0"] + self.phases * self.params_planet["P_orb"]
        savedata = (orders_final,wl,data,blaze,tellurics,T_obs,self.phases,window,self.berv,self.params_planet["V_sys"]+self.Vs,self.airmass,SN)
        with open(Directions.data_dir+f_save, 'wb') as specfile:
            #with open("meta.json","w") as f :  
            #    json.dump(self.metadata,f)
            pickle.dump(savedata,specfile)
            print("END - "+str(len(orders_final))+" orders saved in "+Directions.data_dir+f_save)
if __name__=="__main__" : 
    A = ZOMEXDS(DATA_DIR+"spirou/orders_spirou.dat",DATA_DIR+"models/HD189/HD189_CO.h5",DATA_DIR+"WASP33/params.json")
    A.features(DATA_DIR+"spirou/WASP33.pkl")
    A.load_star(DATA_DIR+"models/star_models/WAVE_PHOENIX-ACES-AGSS-COND-2011.fits",DATA_DIR+"models/star_models/lte05000-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits")
    A.load_tellurics(DATA_DIR+"spirou/tellurics_ESO.txt")
    A.run(l_orders="all")