import numpy as np
from scipy import interpolate

C_KMS      = 299792.458 #km.s-1

def prepare_to_likelihood(config,wl,flux,orders,params):
    mod_2D=[]
    for order in range(len(orders)) : 
        mod_dic = dict(nord=orders[order],wavelength=wl[order],absorption=flux[order])
        mod_2D_order = modfunc.Model_2D(mod_dic)
        mod_2D_order.create_interp()
        mod_2D.append(mod_2D_order)
    sig_v_int = 1.15   ### Half-width of the window [km/s] (we take half of SPIRou pixel)
    N_v_int   = 7     ### Number of points of the integration
    ddv = np.linspace(-sig_v_int,sig_v_int,N_v_int)
    
    final_model = []
    final_data = []
    final_std = []
    final_number = []
    
    for i in range(config["num_transit"]):
        
        #we only select window>0.2
        start = np.where(params["window"][i]>0.2)[0][0] 
        end =  np.where(params["window"][i]>0.2)[0][-1]+1 

        
        tot_indiv = modfunc.total_model(params["Kp"],params["Vsys"],mod_2D,
                                        params["orders"][i],
                                        params["wmean"][i],
                                        params["V"][i],params["phase"][i],params["window"][i],params["Vstar"][i],ddv,params["proj"][i])
        tot_indiv.fill_model()
        indiv_model= tot_indiv.bin_model()
        indiv_data =[]
        indiv_std = []
        number = 0
        for j in range(len(params["orders"][i])):
            #print(data["intensity"][i][j][start])
            indiv_data= indiv_data+(((params["intensity"][i][j][:,50:-50]).T-np.mean((params["intensity"][i][j][:,50:-50]).T,axis=0)).T)[start:end].tolist() #The list format allows not to care about shapes
            indiv_std = indiv_std+(np.asarray([params["std"][i][j][50:-50]]*(end-start))).tolist() #duplicate Std end-start times
            #print(len(indiv_data))
            number+=end-start
        final_model = final_model+indiv_model # concatenate the models to have a list of spectra
        final_data = final_data+indiv_data
        final_std = final_std+indiv_std# same here for the data    
        final_number.append(number)
    return final_data,final_model,final_std,final_number

def _shift_model_one_order(flux_order,wl,V_data,W_mean,dvp,phases,ddv,window) : 
    """
    Shifting and interpolating over velocities of the data (for same size)
    """
    flux_order = interpolate.interp1d(wl,flux_order,kind='linear')
    model_ret = np.zeros((len(phases),len(V_data)))
    for j in range(len(phases)) : 
        I_tmp= np.zeros(len(V))
        for dd in ddv:
            I_tmp += flux_order(((V_data+dd-dvp[j])/C_KMS+1.0)*W_mean)*window[j]
        I_tmp = I_tmp/len(ddv)### Average values to be closer to measured values
        #I_tmp = np.mean(I_tmp)
        model_ret[j] = I_tmp
    return model_ret

def _pca_one_order(flux_shifted,proj) : 
    """
    Apply PCA to a flux array of a model of exoplanet.
    Inputs : 
        -> flux_shifted : flux in the geo frame
        -> proj : the projectors FROM THE DATA, since we need to apply the same pca for the model as for the data
    """
    Il    = np.log(flux_shifted+1.0)
    im    = 0.0
    ist   = 1.0 
    #im    = np.tile(np.nanmean(Il,axis=0),(len(Il),1))
    #ist   = np.tile(np.nanstd(Il,axis=0),(len(Il),1))
    ff =(Il-im)/ist
    model_ret= np.exp((ff-np.matmul(proj,ff))*ist+im)-1.0
    model_ret = model_ret.T
    model_ret = model_ret[50:-50] #To avoid values on the side
    model_ret -= np.mean(model_ret,axis=0)
    model_ret = model_ret.T
    return model_ret

def shift_model(flux,wl,V_data,orders ,W_mean,K_p,V_sys,phases,V_star,window,proj) : 
    """
    flux : list of fluxs (or radius in transmission) for each order
    wl : list of wl for each order of the model.
    orders : list of orders ["32","33"...]
    phases : list of phases
    """
    sig_v_int = 1.15   ### Half-width of the window [km/s] (we take half of SPIRou pixel)
    N_v_int   = 7     ### Number of points of the integration
    ddv = np.linspace(-sig_v_int,sig_v_int,N_v_int)

    DVP = K_p*np.sin(2.0*np.pi*phases)+V_sys+V_star
    final_fluxs = []
    for i in range(len(orders)) :  #For each order 
        model_ret = _shift_model_one_order(flux[i],wl[i],V_data,W_mean,DVP,phases,ddv,window)
        model_ret = _pca_one_order(model_ret,proj[i])
        final_fluxs.append(model_ret) #List of list
    return final_fluxs

