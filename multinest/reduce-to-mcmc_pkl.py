#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May 17 14:44:37 2021

@author: florian
"""
import numpy as np
import pickle

C_KMS = 299792.458  #km/s 
DATA_DIR="D:/IRAP/Doctorat/data/"
REDUCED_FILE = DATA_DIR+"WASP33/reduced/WASP33_read_reduced.pkl"
OUT_FILE = DATA_DIR+"WASP33/reduced/WASP33_read_reduced_to_mcmc.pkl"

with open(REDUCED_FILE,'rb') as ccfile:
    orders,W_data,I_data,T_obs,phase,window,berv,Vc,SN, proj = pickle.load(ccfile)


lambdas = np.zeros((2,130))

orders_final = []
I_final = []
V_data = []
Std_tot = []
Vstar = Vc-berv
Wmean_tot = []
proj_final = []

orders_to_select = orders
print(orders_to_select)
for k in range(len(orders)):
    if orders[k] in orders_to_select:
        orders_final.append(orders[k])

        Wmean = np.mean(W_data[k])
        Wmean_tot.append(Wmean)

        V_corr =C_KMS*(W_data[k]/Wmean - 1.)
        V_data.append(V_corr)

        I_final.append(I_data[k])

        #We fit a second order parabola to the Std data
        Std = np.zeros(np.shape(I_data[k])[1])
        for i in range(np.shape(I_data[k])[1]):
            Std[i] = (np.std(I_data[k][:,i]))
        fit2 = np.polyfit(V_corr,Std,2)
        Stdfit = np.poly1d(fit2)
        Std_tot.append(Std)

        proj_final.append(proj[k])

        lambdas[:,orders[k]] = [W_data[k][0],W_data[k][-1]]
#    Std_tot.append(Stdfit(V_corr))

    else:
        continue
orders_final= np.array(orders_final)
savedata = (orders_final,Wmean_tot,V_data,I_final,Std_tot,phase,window,Vstar,proj_final)
with open(OUT_FILE, 'wb') as specfile:
    pickle.dump(savedata,specfile)
    











