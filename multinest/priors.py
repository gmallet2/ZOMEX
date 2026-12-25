"""
Created on Wed May  4 15:22:01 2022
Modified on 25/12/2026
@author: florian and gregoire
"""

class Priors():
    
    @staticmethod
    def GeneralPrior(r,PriorType,x1,x2):
        if PriorType=='DELTA':
            return Priors.DeltaFunctionPrior(r,x1,x2)
        elif PriorType=='U':
            return Priors.UniformPrior(r,x1,x2)
        elif PriorType=='LOG':
            return Priors.LogPrior(r,x1,x2)
        elif PriorType=='GAUSS':
            return Priors.GaussianPrior(r,x1,x2)
        elif PriorType=='JEFF':
            return Priors.JeffreysPrior(r,x1,x2)
        else:
            print('Unrecognised prior')
            return 1
    @staticmethod
    def DeltaFunctionPrior(r,x1,x2):
        """Uniform[0:1]  ->  Delta[x1]"""
        return x1
    @staticmethod
    def UniformPrior(r,x1,x2):
        """Uniform[0:1]  ->  Uniform[x1:x2]"""
        return x1+r*(x2-x1)
    @staticmethod
    def LogPrior(r,x1,x2):
        """Uniform[0:1]  ->  LogUniform[x1:x2]"""
        from math import log10
        if (r <= 0.0):
                return -1.0e32
        else:
            lx1=log10(x1); lx2=log10(x2)
            return 10.0**(lx1+r*(lx2-lx1))
    @staticmethod
    def GaussianPrior(r,mu,sigma):
        """Uniform[0:1]  ->  Gaussian[mean=mu,variance=sigma**2]"""
        from math import sqrt
        from scipy.special import erfcinv
        if (r <= 1.0e-16 or (1.0-r) <= 1.0e-16):
            return -1.0e32
        else:
            return mu+sigma*sqrt(2.0)*erfcinv(2.0*(1.0-r))
