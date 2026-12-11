#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jul 16 14:07:36 2021

@author: florian
"""
#Inspired from code create_templates.py from ATMOSPHERIX (Klein et al. 2024).

import numpy as np
import os
import convolve_templates as conv
from ZOMEX_FM import ZOMEXFM

c0 = 299792458.0
G = 6.67e-11
h_planck =  6.62607015e-34
k_boltzmann = 1.380649e-23

#just a function for the normalisation. Might not be so useful
def strided_app(a, L, S ):  # Window len = L, Stride len/stepsize = S
    nrows = ((a.size-L)//S)+1
    n = a.strides[0]
    return np.lib.stride_tricks.as_strided(a, shape=(nrows,L), strides=(S*n,n))

def B(wl_nm, T):
    """
    Planck Fonction with input in nanometer (and kelvin) ;
    """
    wl=wl_nm*1e-9  # nm -> m
    return (2*h_planck*c0**2/wl**5)/(np.exp(h_planck*c0/(wl*k_boltzmann*T))-1.)
nf = 501

type_templ = "transmission"
# type_templ = "emission"

R_unit = "cm"
R_unit = "none"
Rs =0.375* 696340000.0 # in solpltar unit
Ts = 3600.
Rp = 0.5485*69911000.0


class Template() : 
    """
    flux has to be in nanometer.
    """
    def __init__(self,f_model,f_orders_spirou,outdir,type_template="emission"): 
        if type_template =="transmission":
            raise(ValueError,"Transmission not implemented ;")
        self.wl,self.flux = ZOMEXFM.load_spectrum(f_model)
        print(self.flux.ndim)
        if self.flux.ndim > 1 : raise(NotImplementedError,"Still not implemented...lots of work to do it :/")
        self.metadat = ZOMEXFM.load_metadata(f_model)
        self.orders_spirou = np.loadtxt(f_orders_spirou)
        self.out_dir= outdir
    def _create_template_one_order(self,order,dir_out) : 
        list_ord=np.arange(31,80)
        no=np.where(self.orders_spirou[:,0]==list_ord[order])[0][0]
        lmin = self.orders_spirou[no,1]
        lmax = self.orders_spirou[no,2]

        wl_order = self.wl[np.where((self.wl>lmin*0.95) & (self.wl<lmax*1.05))]
        flux_order = self.flux[np.where((self.wl>lmin*0.95) & (self.wl<lmax*1.05))]

        out = np.zeros((2,np.shape(wl_order)[0]))


        out[0, :] = wl_order

        if type_templ == "transmission":
            raise ValueError("Transmission not implemented")
        else:
            out[1,:] = flux_order*(Rp/Rs)**2/np.pi/B(wl_order, Ts)
  
        if self.broadening:
            conv_wl,conv_planet = conv.rotate(out[1],out[0],0.0,0.0)
            out = np.zeros((2,len(conv_wl)))
            out[0] = conv_wl
            out[1] = conv_planet
                
        if self.norm:
            out_final = np.zeros((2,len(out[1])-nf+1))
            try :
                win = np.percentile(strided_app(out[1],nf,1),0.5, axis=-1)
            except:
                print ("Removed order : ",list_ord[no])
                return
            out_final[0]  =out[0][int((nf-1)/2):-int((nf-1)/2)]
            if type_templ == "transmission":
                out_final[1] = win - out[1][int((nf-1)/2):-int((nf-1)/2)]
            else:
                out_final[1] = out[1][int((nf-1)/2):-int((nf-1)/2)]-win
            
            np.savetxt(self.out_dir+"template"+str(list_ord[order])+".txt",out_final.T)

        else:
            out_final = np.zeros((2,len(out[1])))

            out_final[0]  =out[0]
            out_final[1] = out[1]
            
            np.savetxt(self.out_dir+"template"+str(list_ord[order])+".txt",out_final.T)


    def create_template(self,dir_out,norm=True,broadening=True) :
        self.norm=norm
        self.broadening=broadening
        list_ord = np.arange(31,80) 
        for i in range(len(list_ord)): self._create_template_one_order(i,dir_out)