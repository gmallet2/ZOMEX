#File loading and saving in H5 format !
import h5py
import numpy as np
"""
Structure of the file : 
Group data
    Group "31" : 
        Group "1" -> phase index 1
        Group "2é ->...
Group phase : array of the phases

FULL-SPECTRUM layout (new, used by ZOMEXEmission.run_simulation) : 
Group phase : array of the phases (radians)
Group full : 
    Dataset "wl"   : wavelength (nm), strictly increasing, shape (n_wl,)
    Dataset "flux" : spectra, shape (n_phases, n_wl), chunked so that a slice in wavelength is read quickly
"""
class ZOMEXFM:
    @classmethod
    def save_data(_, filename, phase_index, order, wl, data):
        """
        Save wavelength and spectrum for one order and phase.
        """

        with h5py.File(filename, "a") as f:

            data_group = f.require_group("data")
            order_group = data_group.require_group(str(order))

            # Save wavelength
            if "wl" not in order_group:
                order_group.create_dataset("wl", data=wl)

            # Save spectrum
            phase_name = str(phase_index)

            if phase_name in order_group:
                del order_group[phase_name]

            order_group.create_dataset(phase_name, data=data)

    @classmethod
    def load_data(_, filename, phase, order):
        with h5py.File(filename, "r") as f:

            order_path = f"data/{order}"

            if order_path not in f:
                raise KeyError(f"Order {order} does not exist.")

            order_group = f[order_path]

            phase_name = str(phase)

            if phase_name not in order_group:
                raise KeyError(
                    f"Phase {phase} does not exist for order {order}."
                )

            wl = order_group["wl"][:]
            data = order_group[phase_name][:]

        return wl, data
    @classmethod
    def create_full(_, filename, phases, wl, chunk=20000, dtype="float64"):
        """
        Creates (or overwrites) a file in the full-spectrum layout, with an empty "full/flux" dataset to be filled by blocks.
        Inputs : 
            -> phases : array of phases in radians ;
            -> wl : the wavelength array (nm) ;
            -> chunk : number of wavelengths per HDF5 chunk ;
            -> dtype : "float64" or "float32" (halves the size of the file, relative precision 6e-8 is largely enough)
        """
        n_ph, n_wl = len(phases), len(wl)
        with h5py.File(filename, "w") as f:
            f.create_dataset("phase", data=np.asarray(phases))
            f.create_dataset("full/wl", data=np.asarray(wl))
            f.create_dataset("full/flux", shape=(n_ph, n_wl), dtype=dtype,
                             chunks=(min(n_ph, 128), min(chunk, n_wl)))

    @classmethod
    def load_slice(_, filename, wl_min, wl_max):
        """
        Reads, in a full-spectrum file, only the wavelengths in [wl_min, wl_max] (plus one point on each side), for ALL the phases.
        Returns wl (n,) and flux (n_phases, n) in float64.
        """
        with h5py.File(filename, "r") as f:
            if "full" not in f:
                raise KeyError("This file is not in the full-spectrum layout (no group 'full').")
            wl = f["full/wl"][:]
            i0, i1 = np.searchsorted(wl, [wl_min, wl_max])
            i0, i1 = max(i0 - 1, 0), min(i1 + 1, len(wl))
            if i1 - i0 < 2:
                raise ValueError(f"No model between {wl_min:.2f} and {wl_max:.2f} nm (the file covers {wl[0]:.2f}-{wl[-1]:.2f} nm).")
            return wl[i0:i1], f["full/flux"][:, i0:i1].astype(np.float64)

    @classmethod
    def load_phases(_,filename) : 
        """
        Returns the phase in radians ([0,2*pi])
        """
        with h5py.File(filename, "r") as f :
            return f["phase"][:]