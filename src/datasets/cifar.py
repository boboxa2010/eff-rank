import shutil

import safetensors
import safetensors.torch
import torchvision
from tqdm.auto import tqdm

from src.datasets.base_dataset import BaseDataset
from src.utils.io_utils import ROOT_PATH, read_json, write_json
from src.datasets.data_utils import sparse2coarse


class CIFARDataset(BaseDataset):
    """
    CIFAR datasets family

    list of available datasets:
    - CIFAR10
    - CIFAR100
    - CIFAR100(coarse)

    https://www.cs.toronto.edu/~kriz/cifar.html
    """

    def __init__(self, dataset: str, name="train", *args, **kwargs):
        """
        Args:
            name (str): partition name
        """
        if dataset not in ("cifar10", "cifar100", "cifar100coarse"):
            raise ValueError(f"Invalid dataset provided: {dataset}")
    
        self.dataset = dataset

        index_path = ROOT_PATH / "data" / self.dataset / name / "index.json"

        # each nested dataset class must have an index field that
        # contains list of dicts. Each dict contains information about
        # the object, including label, path, etc.
        if index_path.exists():
            index = read_json(str(index_path))
        else:
            index = self._create_index(name)

        super().__init__(index, *args, **kwargs)

    def _create_index(self, name):
        """
        Create index for the dataset. The function processes dataset metadata
        and utilizes it to get information dict for each element of
        the dataset.

        Args:
            name (str): partition name
        Returns:
            index (list[dict]): list, containing dict for each element of
                the dataset. The dict has required metadata information,
                such as label and object path.
        """
        index = []
        data_path = ROOT_PATH / "data" / self.dataset / name
        data_path.mkdir(exist_ok=True, parents=True)

        transform = torchvision.transforms.ToTensor()

        dataset = torchvision.datasets.CIFAR10 if self.dataset == "cifar10" else torchvision.datasets.CIFAR100

        cifar_data = dataset(
            str(data_path), train=(name == "train"), download=True, transform=transform
        )

        if self.dataset == "cifar100coarse":
            cifar_data.targets = sparse2coarse(cifar_data.targets)
        
        print(set(list(cifar_data.targets)))

        print(f"Parsing {self.dataset} metadata for part {name}...")
        # wrapper over torchvision dataset to get individual objects
        # with some small changes in BaseDataset, torchvision dataset
        # can be used as is without this wrapper
        # but we use wrapper
        for i in tqdm(range(len(cifar_data))):
            # create dataset
            img, label = cifar_data[i]

            save_dict = {"tensor": img}
            save_path = data_path / f"{i:06}.safetensors"
            safetensors.torch.save_file(save_dict, save_path)

            # parse dataset metadata and append it to index
            index.append({"path": str(save_path), "label": int(label)})

        if self.dataset == "cifar10":
            shutil.rmtree(data_path / "cifar-10-batches-py")  # remove
        else:
            shutil.rmtree(data_path / "cifar-100-python")  # remove

        # write index to disk
        write_json(index, str(data_path / "index.json"))

        return index
