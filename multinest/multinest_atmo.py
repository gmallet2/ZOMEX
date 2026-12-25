#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan 27 11:03:12 2022
Last modification : 25/12/2026
@author: florian and Gregoire
"""
import pymultinest
from argparse import ArgumentParser
from load_data import Data
import os
import petit_model as model
import model_interpolate as interpmod
import calculate_likelihood as like_HR
from priors import Priors
from create_model import Model,NormalModel,TemplateModel
from model_interpolate import shift_model
def mpi_print(*args):
    print(*args)
        
os.environ["OMP_NUM_THREADS"] = "1"

# First read the command line
def parse_cmdline_args():
    parser = ArgumentParser()
    g = parser.add_argument_group("Physical model")
    g.add_argument("--winds", action="store_true", help="Include rotation and or superrotation")

    g = parser.add_argument_group("Statistical model")
    g.add_argument(
        "--data",
        required=True,
        metavar="PY_FILE",
        help="Python file defining planet data (J* observations, ...) to use",
    )

    g.add_argument(
        "--like",
        choices=["Brogi","Gibson","Gibson_global","Gibson_transit"],
        required=True,
        help="likelihood to use",
    )
    g = parser.add_argument_group("MCMC")
    g.add_argument(
        "--resume", action="store_true", help="resume from existing MCMC samples output"
    )

    args = parser.parse_args()
    mpi_print(args)
    return args

global args
args = parse_cmdline_args()



config = dict(
    p_minbar = -8.0,
    p_maxbar = 2.0,
    n_pressure = 130,
    radius_RJ=planet_data["radius_RJ"],
    Rs_Rsun = planet_data["Rs_Rsun"],
    gravity_SI= planet_data["gravity_SI"],
    P0_bar = 0.1,
    HHe_ratio=0.275,  # solar ratio
   #the limit of the SPIRou orders
    lambdas = planet_data["lambdas"],
    orderstot = planet_data["orderstot"],
    pkl = planet_data["pkl"],
    #file with the reduced  datas
    num_transit = planet_data["num_transit"],
    #the eventual presence of winds
    winds = args.winds,
    #name of the LRS file (e.g. HST or JWST) if any
    LRS_file = planet_data["LRS_file"],
)

unprior = dict( kappa_IR=0.001,
        gamma=10**-1.5,
        T_int=500,)

parameters = ["Kp","Vsys","H2O","T_eq"]
n_params = len(parameters)


config.update(unprior)


data_dic = read_d.return_data(config)
theor_spectra = model.Model(config)


d_param = {
    "p_min_log": -6,
    "p_max_log": 2,
    "n_pressures": 100,
    "wl_boundaries": [0.85, 2.6],
    "line_species": ["12C-16O"]}
data = Data("D:/IRAP/Doctorat/data/WASP33/reduced/WASP33_read_reduced.pkl") #Loading all the data (and computing std and velocities)

def prior(cube, ndim, nparams):
    cube[0] = Priors.UniformPrior(cube[0], 50., 200.)# uniform Kp 0:300
    cube[1] = Priors.UniformPrior(cube[1], 0.,20.)  # un
    cube[2] = Priors.UniformPrior(cube[2], -8., -1.0)  # un
    cube[3] = Priors.UniformPrior(cube[3], 100.,3000.)  # un

def loglike(cube, ndim, nparams):
    Kp, Vsys,H2O,T_eq = cube[0], cube[1], cube[2],cube[3]
    param_dic = dict(Kp=Kp, Vsys=Vsys,MMR_H2O=H2O,T_eq=T_eq)

    #Remplacer par une fonction additionnelle qui fait toutes les étapes d'un coup à partir d'un fichier de paramètres global.
    model = TemplateModel(d_param,d_planet_params,f_orders_spirou,"all")
    model = Model(d_param,"D:/IRAP/Doctorat/data/WASP33/params.json")
    model.PT(pt="guillot",T_eq=model.T_eq_from_T_star(),T_int=300.,kappa_IR=0.01,gamma=0.4)
    model.composition(abundances={"H2": 0.74,"He": 0.24,"12C-16O": 1e-3},mean_molar_mass=2.33)
    model.compute_emission_spectrum()
    wl,flux,orders = model.broaden()
    fluxs = shift_model(flux,wl,data.V,"all",K_p,V_sys,data.phases,data.V_star,data.windows,data.proj) #Shifted fluxs for model.
    loglikelihood_HR = like_HR.calc_likelihood_HR(data,model,std,number,args.like)

    return loglikelihood_HR


pymultinest.run(loglike, prior, n_params,outputfiles_basename = 
               "/home/adminloc/Bureau/Atmospheres/Pipeline_v2/ATMOSPHERIX_DATA_RED/Multinest/example/", 
                resume = False, verbose = True,
                n_live_points=400,
                n_iter_before_update=1)