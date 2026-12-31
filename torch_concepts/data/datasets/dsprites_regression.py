import os
import torch
import numpy as np
import logging
from typing import List, Optional, Dict
import sympy
import urllib
import sympytorch
from tqdm import tqdm

from ..base.dataset import ConceptDataset
from ...annotations import Annotations
from ...env import DATA_ROOT
      
logger = logging.getLogger(__name__)

# Default available concept columns in dsprites
DSPRITES_CONCEPTS = ['color', 'shape', 'scale', 'orientation', 'x_position', 'y_position']

IDS_TO_SHAPES = {1: 'square', 2: 'circle', 3: 'heart'}

class DSpritesRegressionDataset(ConceptDataset):
    """DSprites regression dataset with sympy formula-based targets.

    Each sample is a 64x64 grayscale image of a simple shape with known
    generative factors, which are the concepts. The single channel is repeated
    to ``(3, 64, 64)``, the format expected by pretrained RGB backbones. The
    regression target is computed from the concept values with one sympy formula
    per shape.

    Parameters
    ----------
    formulas : dict
        Mapping from shape name ('square', 'circle', 'heart') to a sympy
        formula string. The variables are the concept names ``color``,
        ``shape``, ``scale``, ``orientation``, ``x_position`` and
        ``y_position``. A formula is required for each of the three shapes.
    root : str, optional
        Root directory for caching. Default: ``~/.cache/pyc/dsprites_regression`` (or ``$PYC_CACHE/dsprites_regression``).
    concept_subset : list of str, optional
        Subset of concept names, among the six concepts and ``'target'``: list
        ``'target'`` to keep the regression target. Default: None (all).
    label_descriptions : dict, optional
        Optional dict mapping concept names to descriptions.
    """

    cache_keys = ("formulas",)

    def __init__(
        self,
        formulas: Dict[str, str],
        root: str = None,
        concept_subset: Optional[list] = None,
        label_descriptions: Optional[dict] = None,
    ):

        self.label_descriptions = label_descriptions

        self.formulas = formulas

        self._concept_columns = DSPRITES_CONCEPTS

        # Check validity of formulas
        self._check_concepts_and_formulas()

        # Set the sympy torch formulas for target computation
        self._torch_formulas = {}
        for shape, formula in self.formulas.items():
            torch_exp = sympytorch.SymPyModule(expressions=[sympy.sympify(formula)])
            self._torch_formulas[shape] = torch_exp

        if root is None:
            root = os.path.join(DATA_ROOT, 'dsprites_regression')
        self.root = root

        input_data, concepts_tensor, annotations, graph = self.load()

        super().__init__(
            input_data=input_data,
            concepts=concepts_tensor,
            annotations=annotations,
            graph=graph,
            concept_names_subset=concept_subset,
            name="DSpritesRegressionDataset",
        )

    def _check_concepts_and_formulas(self):
        # Check that there is a formula for each shape
        for shape in IDS_TO_SHAPES.values():
            if shape not in self.formulas:
                raise ValueError(f"Missing formula for shape '{shape}'. Formulas must be provided for all shapes: {list(IDS_TO_SHAPES.values())}")

        # Check whether the formulas contain valide concept names
        for shape, formula in self.formulas.items():
            for var in sympy.sympify(formula).free_symbols:
                if str(var) not in self._concept_columns:
                    raise ValueError(f"Formula for shape '{shape}' contains unknown variable '{var}'. "
                                     f"Valid concept names are: {self._concept_columns}")

    @property
    def raw_filenames(self) -> List[str]:
        return [
            "dsprites_ndarray_co1sh3sc6or40x32y32_64x64.npz",
        ]

    @property
    def processed_filenames(self) -> List[str]:
        return [
            f"concepts.pt",
            f"annotations.pt",
        ]

    def download(self):
        """Download the dSprites dataset from the original source and save to root directory."""

        url = "https://github.com/google-deepmind/dsprites-dataset/raw/master/dsprites_ndarray_co1sh3sc6or40x32y32_64x64.npz"
        filename = self.raw_filenames[0]
        filepath = os.path.join(self.root, filename)

        print(f"Downloading dSprites dataset...")
        print(f"Source: {url}")
        print(f"Destination: {filepath}")

        urllib.request.urlretrieve(url, filepath)
        print(f"\nDownload complete!")

    def build(self):
        """Extract concepts, compute formula targets, save to disk."""

        logger.info(f"Downloading DSprites regression dataset to {self.root}...")

        self.maybe_download()

        logger.info(f"Building DSprites regression dataset")

        # Load dsprties npz file
        dsprites_path = os.path.join(self.root, self.raw_filenames[0])
        dsprites_data = np.load(dsprites_path, allow_pickle=True)
        N = dsprites_data['imgs'].shape[0]

        # Concept order: color, shape, scale, orientation, x_pos, y_pos
        concepts = dsprites_data['latents_values']

        concepts_list = []
        targets_list = []

        # compute the formula-based target for each sample according to its shape
        for idx in tqdm(range(N), desc="Computing targets given user-defined expressions"):
            concept_values = torch.tensor(concepts[idx], dtype=torch.float32)

            # Get shape name
            shape_id = concept_values[1].item()
            shape_name = IDS_TO_SHAPES[shape_id]

            # Compute formula target according to the shape
            var_dict = dict(zip(self._concept_columns, [concept_values[i] for i in range(len(self._concept_columns))]))
            target = self._torch_formulas[shape_name](**var_dict)

            concepts_list.append(concept_values.unsqueeze(0))  # (1, n_concepts)
            targets_list.append([target.item()])

        concepts_tensor = torch.cat(concepts_list, dim=0)
        targets_tensor = torch.tensor(targets_list, dtype=torch.float32)

        # Combine concepts + target
        cy = torch.cat([concepts_tensor, targets_tensor], dim=1)

        # Every concept is stored; ConceptDataset selects concept_subset after loading.
        cy_names = list(self._concept_columns) + ['target']

        cardinalities = tuple([1] * len(cy_names))

        annotations = Annotations(
            labels=cy_names,
            cardinalities=cardinalities,
            types=['continuous'] * len(cy_names),
        )

        torch.save(cy, self.processed_paths[0])
        torch.save(annotations, self.processed_paths[1])

        logger.info(f"DSprites regression dataset saved to {self.processed_dir}")

    def load_raw(self):
        self.maybe_build()
        logger.info(f"Loading DSprites regression dataset from {self.root_dir}")

        # The images are read from the raw file: they are the same for every configuration.
        input_data = np.load(self.raw_paths[0])["imgs"]
        concepts = torch.load(self.processed_paths[0], weights_only=False)
        annotations = torch.load(self.processed_paths[1], weights_only=False)

        return input_data, concepts, annotations, None

    def load(self):
        """Load and optionally preprocess dataset."""
        inputs, concepts, annotations, graph = self.load_raw()
        
        return inputs, concepts, annotations, graph

    def __getitem__(self, item):
        sample = super().__getitem__(item)
        if self.embs_precomputed:
            return sample
        image = torch.tensor(self.input_data[item], dtype=torch.float32)
        sample['inputs']['x'] = image.unsqueeze(0).expand(3, -1, -1)
        return sample

    @property
    def n_samples(self) -> int:
        return self.input_data.shape[0]

    @property
    def n_features(self) -> tuple:
        return tuple(self[0]['inputs']['x'].shape)

    @property
    def shape(self) -> tuple:
        return (self.n_samples, *self.n_features)
