"""
Broadening of 1D model spectra by the planetary rotation and by the instrument. It is used to build the cross-correlation templates (see create_templates.py).

Everything is in km/s and nm, like the rest of ZOMEX.

The spectrum is broadened on its own grid, which has to be regular in ln(lambda) (constant R sampling, as the petitRADTRANS and ZOMEX spectra are) : then a
fixed width in velocity is a fixed width in pixels, and the broadening is just a short convolution. If the grid is not regular, the spectrum is resampled
on a regular one and brought back to the input grid. The output has ALWAYS the same wavelengths as the input.

The kernels are different in emission and in transmission :
    - emission : the whole disc of the planet is seen. Rotation kernel of a disc with linear limb darkening (Gray 2005), I(mu)/I(1) = 1 - eps*(1-mu).
      The ZOMEX limb darkening 0.6*(mu+2/3) is eps = 0.6. The spectrum is broadened linearly.
    - transmission : only a thin ring around the limb is seen. Arcsine kernel (optionally with a faster equatorial jet, "superrotation"). The transit depth is
      proportional to R^2, so R^2 is broadened and the square root is taken (square=True) ; use square=False if your array is already a depth or a flux.
"""
import numpy as np
from scipy.ndimage import convolve1d
from scipy.interpolate import CubicSpline

C_KMS = 299792.458


def sigma_from_resolution(resolution, c_kms=C_KMS):
    """Standard deviation (km/s) of the gaussian instrumental profile of a spectrograph of resolving power R : FWHM = c/R."""
    return c_kms/resolution/(2*np.sqrt(2*np.log(2)))

def gaussian_kernel(sigma_kms, dv_kms):
    """Gaussian instrumental kernel on the velocity grid of step dv (odd length, centered, sum = 1)."""
    if sigma_kms <= 0:
        return np.ones(1)
    K = int(np.ceil(6*sigma_kms/dv_kms))
    k = np.arange(-K, K+1)*dv_kms
    w = np.exp(-0.5*(k/sigma_kms)**2)
    return w/w.sum()


def rotation_kernel(vrot_kms, dv_kms, kind="emission", superrot_kms=0.0, angle_super_deg=25.0, limb_darkening=0.6):
    """
    Rotation kernel on the velocity grid of step dv (odd length, centered, sum = 1 : the flux is conserved).
    Inputs :
        -> vrot_kms : equatorial rotation velocity ;
        -> kind : "emission" (disc, with limb darkening) or "transmission" (thin ring) ;
        -> superrot_kms, angle_super_deg : (transmission only) the equatorial sectors (within angle_super of the equator) go faster by superrot_kms ;
        -> limb_darkening : (emission only) coefficient eps of the linear law I(mu)/I(1) = 1 - eps*(1-mu).
    """
    if kind not in ("emission", "transmission"):
        raise ValueError("kind must be 'emission' or 'transmission'.")
    if kind == "emission" and superrot_kms != 0:
        raise ValueError("The superrotation is only implemented for kind='transmission'.")
    if vrot_kms <= 0 and superrot_kms <= 0:
        return np.ones(1)
    K = int(np.ceil((vrot_kms+superrot_kms)/dv_kms)) + 1
    edges = (np.arange(-K, K+2) - 0.5)*dv_kms#pixel-wide bins centered on k*dv
    if kind == "transmission":
        N = 2000000
        phi=(np.arange(N) + 0.5)*2*np.pi/N               #azimuth along the ring, uniform
        v = vrot_kms*np.cos(phi)
        if superrot_kms > 0:
            equatorial = np.abs(np.sin(phi)) < np.sin(np.radians(angle_super_deg))
            v = v + superrot_kms*np.sign(np.cos(phi))*equatorial
        mass, _ = np.histogram(v, bins=edges)
    else:
        x = np.linspace(-1, 1, 400001)
        eps = limb_darkening
        G = 2*(1-eps)*np.sqrt(1-x**2) + 0.5*np.pi*eps*(1-x**2)   #Gray's profile
        mass, _ = np.histogram(x*vrot_kms, bins=edges, weights=G)
    nz = np.nonzero(mass)[0]
    kernel = mass[nz[0]:nz[-1]+1].astype(float)#the kernel is symmetric : cutting the empty bins keeps it centered
    kernel = 0.5*(kernel + kernel[::-1]) #removes the tiny asymmetry of the numerical sampling (points exactly on a bin edge)
    return kernel/kernel.sum()


def _is_regular_in_lnwl(wl, tol=1e-3):
    dln = np.diff(np.log(wl))
    return np.max(np.abs(dln/np.median(dln) - 1)) < tol


def broaden(wl, flux, sigma_kms=0.0, vrot_kms=0.0, kind="emission", superrot_kms=0.0, angle_super_deg=25.0,
            limb_darkening=0.6, square=True, axis=-1):
    """
    Broadens a spectrum by the planetary rotation (vrot_kms) and by the instrument (sigma_kms, see sigma_from_resolution) ; returns the broadened flux on the SAME wavelengths.
    Inputs :
        -> wl : wavelengths (nm), strictly increasing ;
        -> flux : spectrum, 1D, or 2D (for example phases x wavelengths, with axis=-1) ;
        -> see rotation_kernel for kind, superrot_kms, angle_super_deg, limb_darkening ;
        -> square : (transmission only) flux is a radius, broaden its square. False if flux is already linear (depth, flux).
    The pixels closer than a few kernel half-widths (a few km/s) to both ends of the spectrum are not reliable : keep a margin.
    """
    use_square = (kind == "transmission") and square
    y = flux**2 if use_square else flux
    if _is_regular_in_lnwl(wl):#Normally it's regular...
        wl_u, y_u = wl, y
        dv = C_KMS*np.log(wl[-1]/wl[0])/(wl.size-1)
    else:                                                    #resampling on a regular grid, as fine as the finest part of the input grid
        step = np.min(np.diff(np.log(wl)))
        n = int(np.ceil(np.log(wl[-1]/wl[0])/step)) + 1
        wl_u = wl[0]*np.exp(np.arange(n)*np.log(wl[-1]/wl[0])/(n-1))
        y_u = CubicSpline(wl, y, axis=axis)(wl_u)
        dv = C_KMS*np.log(wl[-1]/wl[0])/(n-1)
    kernel = np.convolve(rotation_kernel(vrot_kms, dv, kind, superrot_kms, angle_super_deg, limb_darkening),
                         gaussian_kernel(sigma_kms, dv))
    out = convolve1d(y_u, kernel, axis=axis, mode="nearest")
    if wl_u is not wl:
        out = CubicSpline(wl_u, out, axis=axis)(wl)
    return np.sqrt(np.clip(out, 0, None)) if use_square else out