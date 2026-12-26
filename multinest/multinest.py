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
import calculate_likelihood as like_HR
from priors import Priors
from create_model import TemplateModel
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

parameters = {
    "Kp":      (50., 200.),
    "Vsys":    (0., 20.),
    "H2O":     (-8., -1.),
    "T_eq":    (100., 3000.),
}
fixed_parameters = {
    "kappa_IR": 0.001,
    "gamma": 10**-1.5,
    "T_int": 500.,}
d_param = {
    "p_min_log": -6,
    "p_max_log": 2,
    "n_pressures": 100,
    "wl_boundaries": [0.85, 2.6],
    "line_species": ["12C-16O"]}
data = Data("D:/IRAP/Doctorat/data/WASP33/reduced/WASP33_read_reduced.pkl") #Loading all the data (and computing std and velocities)

parameters_names = list(parameters.keys())
n_params = len(parameters_names)

def prior(cube, ndim, nparams):
    for i, name in enumerate(parameters_names):
        p_min, p_max = parameters[name]
        cube[i] = Priors.UniformPrior(cube[i], p_min, p_max)

def loglike(cube, ndim, nparams):
    param_dic = {
        name: cube[i] for i, name in enumerate(parameters_names)}
    param_dic.update(fixed_parameters)

    # Création du modèle
    template = TemplateModel(d_param, d_planet_params,f_orders_spirou, "all")

    wl, flux, orders = template.compute_template()

    # Décalage Doppler
    fluxs = shift_model(flux, wl, data.V, "all",param_dic["Kp"],param_dic["Vsys"],data.phases, data.V_star,data.windows, data.proj)

    loglikelihood_HR = like_HR.calc_likelihood_HR(data, template, std, number, args.like)

    return loglikelihood_HR

pymultinest.run(loglike, prior, n_params,outputfiles_basename = 
               "/home/adminloc/Bureau/Atmospheres/Pipeline_v2/ATMOSPHERIX_DATA_RED/Multinest/example/", 
                resume = False, verbose = True,
                n_live_points=400,
                n_iter_before_update=1)
pymultinest.run(loglike,prior,n_params,
    outputfiles_basename="/home/adminloc/Bureau/Atmospheres/Pipeline_v2/ATMOSPHERIX_DATA_RED/Multinest/example/",
    resume=False,verbose=True,n_live_points=400,n_iter_before_update=1)