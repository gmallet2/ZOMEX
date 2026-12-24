import numpy as np
import model_interpolate_functions as modfunc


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
