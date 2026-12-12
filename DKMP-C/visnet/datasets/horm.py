import lmdb
import pickle

import torch
from torch_geometric.data import Data, InMemoryDataset
from tqdm import tqdm


class HORM(InMemoryDataset):
    """
    HORM (Hessian Dataset for Optimizing Reactive MLIP) dataset.

    This dataset contains molecular configurations with energies and forces
    for reactive systems, stored in LMDB format. Each entry is a pickled
    torch_geometric Data object with the following fields:
        - charges: atomic numbers (int32)
        - pos: atomic positions (float32)
        - energy: total energy (float64 scalar)
        - forces: atomic forces (float32)
        - one_hot: one-hot encoded atom types
        - natoms: number of atoms
        - hessian, freq, eig_values, force_constant: vibrational properties

    The LMDB file should be placed under <root>/raw/.
    """

    def __init__(self, root, transform=None, pre_transform=None, dataset_arg=None):
        """
        Args:
            root: Root directory where the dataset should be saved.
            transform: A transform to apply to each data object (optional).
            pre_transform: A transform to apply before saving (optional).
            dataset_arg: Name of the molecule/dataset (e.g., "RGD1").
        """
        self.molecule = dataset_arg or "RGD1"
        super(HORM, self).__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self):
        return [f"{self.molecule}.lmdb"]

    @property
    def processed_file_names(self):
        return [f"horm-{self.molecule}.pt"]

    def download(self):
        # Data is already placed in the raw directory by the user.
        pass

    def process(self):
        for raw_path, processed_path in zip(self.raw_paths, self.processed_paths):
            env = lmdb.open(raw_path, readonly=True, subdir=False, lock=False)

            samples = []
            with env.begin() as txn:
                cursor = txn.cursor()
                keys = []
                for key, _ in cursor:
                    if key == b"length":
                        # skip metadata entry
                        continue
                    keys.append(key)
                cursor.close()

                # Sort keys numerically for consistent ordering
                keys.sort(key=lambda k: int(k))

                for key in tqdm(keys, total=len(keys), desc=f"Processing {self.molecule}"):
                    value = txn.get(key)
                    entry = pickle.loads(value)

                    z = entry.charges.long()
                    pos = entry.pos.float()
                    y = entry.energy.clone().detach().float().reshape(1, 1)
                    dy = entry.forces.float()

                    data = Data(z=z, pos=pos, y=y, dy=dy)

                    if self.pre_filter is not None:
                        data = self.pre_filter(data)

                    if self.pre_transform is not None:
                        data = self.pre_transform(data)

                    samples.append(data)

            env.close()

            data, slices = self.collate(samples)
            torch.save((data, slices), processed_path)
