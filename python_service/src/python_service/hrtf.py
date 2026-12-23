from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree


class HRTFDatabase:
    """Head-related impulse responses (HRIRs) read from a SOFA file.

    SOFA files are HDF5 containers. Axes follow the SOFA convention:
    x = front, y = left, z = up, azimuth counter-clockwise from the front.
    """

    def __init__(self, sofa_file_path: str | Path):
        with h5py.File(sofa_file_path, "r") as sofa:
            positions = sofa["SourcePosition"][()]  # (N, 3): azimuth deg, elevation deg, metres
            self.hrirs = sofa["Data.IR"][()]  # (N, 2 ears [left, right], samples)
            self.sample_rate = int(sofa["Data.SamplingRate"][0])

        azimuth, elevation = np.radians(positions[:, 0]), np.radians(positions[:, 1])
        unit_vectors = np.column_stack([
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ])
        # Searching unit vectors instead of angles avoids the 0/360 degree wraparound.
        self._tree = cKDTree(unit_vectors)

    def nearest_indices(self, directions: np.ndarray) -> np.ndarray:
        """Index into `hrirs` of the closest measurement for each (N, 3) unit vector."""
        _, indices = self._tree.query(directions)
        return indices
