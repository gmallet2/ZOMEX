#File loading and saving in H5 format !
import h5py
import numpy as np
import json
"""
Structure of the file : 
Group phase : array of the phases (radians)
Group full : 
    Dataset "wl"   : wavelength (nm), strictly increasing, shape (n_wl,)
    Dataset "flux" : spectra, shape (n_phases, n_wl) or (n_wl), chunked so that a slice in wavelength is read quickly
    Attr "metadata" : a .json dump of all the metadata of the group.
"""
class ZOMEXFM:
    @classmethod
    def save_multiphases_spectrum(_, filename, phases, wl, flux, metadata, chunk=20000, dtype="float64"):
        """
        Creates (or overwrites) a file in the full-spectrum layout, with an empty "flux" dataset to be filled by blocks.
        Inputs : 
            -> phases : array of phases in radians ;
            -> wl : the wavelength array (nm) ;
            -> metadata (dict) : metadata of the spectrum (model, temperatures, composition...)
            -> chunk : number of wavelengths per HDF5 chunk ;
            -> dtype : "float64" or "float32" (halves the size of the file, relative precision 6e-8 is largely enough)
        """
        n_ph, n_wl = len(phases), len(wl)
        with h5py.File(filename, "w") as f:
            f.create_dataset("phase", data=np.asarray(phases))
            f.create_dataset("wl", data=np.asarray(wl))
            f.create_dataset("flux", data=flux, dtype=dtype,chunks=(min(n_ph, 128), min(chunk, n_wl)))
            f.attrs["metadata"] = json.dumps(metadata,ensure_ascii=False)
    @classmethod
    def save_spectrum(_, filename, wl, metadata, data,):
        with h5py.File(filename, "w") as f:
            f.create_dataset("wl", data=np.asarray(wl))
            f.create_dataset("flux", data=np.asarray(data))
            f.attrs["metadata"] = json.dumps(metadata,ensure_ascii=False)

    @classmethod
    def load_metadata(_,filename) : 
        with h5py.File(filename, "r") as f:
            return json.loads(f.attrs["metadata"])
    @classmethod
    def load_spectrum(_, filename, wl_min=None, wl_max=None):
        """
        Reads, in a full-spectrum file, only the wavelengths in [wl_min, wl_max] (plus one point on each side), for ALL the phases.
        Returns wl (n,) and flux (n_phases, n) in float64.
        """
        with h5py.File(filename, "r") as f:
            if "flux" not in f:
                raise KeyError("This file is not in the full-spectrum layout (no group 'full').")
            wl = f["wl"][:]
            if wl_min==None :
                return wl,f["flux"][:]
            else : 
                i0, i1 = np.searchsorted(wl, [wl_min, wl_max])
                i0, i1 = max(i0 - 1, 0), min(i1 + 1, len(wl))
                if i1 - i0 < 2:
                    raise ValueError(f"No model between {wl_min:.2f} and {wl_max:.2f} nm (the file covers {wl[0]:.2f}-{wl[-1]:.2f} nm).")
                flux = f["flux"]
                if flux.ndim == 1:
                    result = flux[i0:i1].astype(np.float64)
                elif flux.ndim == 2:
                    result = flux[:, i0:i1].astype(np.float64)
                else:
                    raise ValueError("Unsupported flux dimensions.")
                return wl[i0:i1], result

    @classmethod
    def load_phases(_,filename) : 
        """
        Returns the phase in radians ([0,2*pi])
        """
        with h5py.File(filename, "r") as f :
            return f["phase"][:]