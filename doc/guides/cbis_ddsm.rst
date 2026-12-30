:orphan:

CBIS-DDSM
=========

:class:`~torch_concepts.data.CBISDDSMDataset` provides the Curated Breast Imaging
Subset of the Digital Database for Screening Mammography (DDSM). Each sample is
one abnormality in one view of a breast. The primary reference of the dataset is
`Lee et al., A curated mammography data set for use in computer-aided detection
and diagnosis research, Scientific Data 4, 170177 (2017)
<https://doi.org/10.1038/sdata.2017.177>`_. The images are scans of film
mammograms. The authors decompressed the original DDSM files, converted the
scanner intensities to optical density, and released the results as 16-bit
grayscale DICOM files. The loader reads these released files, so this processing
is already applied.

Acquisition and layout
----------------------

Install the data extras (including ``pydicom`` and ``tables``). The dataset first
tries to download the selected metadata CSV and missing image series from TCIA's
public NBIA API. Only the series of the requested abnormality type, split, and
image type are downloaded, and existing local images are reused. NBIA transfers
whole series, which can contain both a crop and a mask. Only the requested images
are kept. The download can require substantial time and disk space.

If a transfer fails, or a downloaded file cannot be matched to its CSV row, the
dataset raises an error with the cause and the instructions for a manual download.
Completed files are kept for the next attempt. Incomplete transfers and
temporary ZIP archives are removed. Network requests use a 60-second timeout.

For manual acquisition, use the NBIA Data Retriever from the `official TCIA
collection <https://www.cancerimagingarchive.net/collection/cbis-ddsm/>`_. Download
the full mammogram and ROI/crop products needed for your selection, and place
the metadata CSVs and images as follows:

.. code-block:: text

   root/
     raw/
       mass_case_description_train_set.csv
       mass_case_description_test_set.csv
       calc_case_description_train_set.csv
       calc_case_description_test_set.csv
     images/                         # any directory name
       .../StudyUID/SeriesUID/000000.dcm
       .../StudyUID/SeriesUID/000001.dcm
     <config_id>/processed/          # created by PyC, one per configuration, without images
       mass/train/cropped/
         concepts.h5
         annotations.pt
         metadata.h5

Only the selected CSV and images are required. DICOMs may be anywhere below
``root``. Local files are matched to the CSV references by the last three
components of their path (``StudyUID/SeriesUID/filename.dcm``). Whitespace around
the references, such as the trailing newlines of some CSV cells, is ignored.
Exactly one local file must match each reference. Otherwise, an error identifies
the reference, the CSV row, and the column. In particular, two local copies of the
same file raise an error. If the files were exported with other directory or file
names, restore the names used in the CSV.

The names of the files returned by the API can differ from those in the CSV. For
example, a series with a crop and a mask can be returned as ``00000001.dcm`` and
``00000002.dcm``, while the CSV refers to ``000000.dcm`` and ``000001.dcm``. The
downloader selects the file of a CSV reference as follows:

1. A file with the same name as in the CSV is used.
2. Otherwise, if the series contains a single file and a single file is
   requested, that file is used.
3. Otherwise, if a single file is requested, the downloader uses the only file
   whose DICOM attribute SeriesDescription corresponds to the selected image type:
   ``full mammogram images``, ``cropped images``, or ``ROI mask images`` (ignoring
   case and extra whitespace).

In all other cases, the download stops with the instructions for a manual
download. The StudyInstanceUID and SeriesInstanceUID in the DICOM headers must
match the CSV reference. The selected file is saved under the name used in the
CSV, with its content unchanged. See the `official NBIA download API documentation
<https://wiki.cancerimagingarchive.net/display/Public/NBIA+Search+REST+API+Guide>`_.

The processed files are stored separately for each combination of abnormality
type, split, image type, and transform. They contain the concepts, annotations,
and metadata, while the images are read from the DICOM files. After editing CSVs
or moving images within the root, delete the corresponding processed directory to
rebuild it. The entire root can be moved without rebuilding. The images have
different sizes, and ``n_features`` and ``shape`` describe the first sample. Use a
transform that resizes or pads the images to load them in batches.

API and sample identity
-----------------------

For a complete loading and Lightning CBM training example, see
:doc:`/auto_examples/data/07_cbis_ddsm`.

.. code-block:: python

   from torch_concepts.data import CBISDDSMDataset

   dataset = CBISDDSMDataset(
       root="/path/to/cbis_ddsm",
       abnormality_type="mass",   # or "calcification"
       split="train",            # or "test"
       image_type="cropped",     # or "full", "mask"
       transform=None,
       concept_subset=None,
   )
   x = dataset[0]["inputs"]["x"]
   source = dataset.metadata.iloc[0]

For Lightning training, :class:`~torch_concepts.data.CBISDDSMDataModule` loads
both official CSVs and provides the DataLoaders:

.. code-block:: python

   from torch_concepts.data import CBISDDSMDataModule

   datamodule = CBISDDSMDataModule(
       root="/path/to/cbis_ddsm",
       abnormality_type="mass",
       image_type="cropped",
       transform=resize_image,       # callable receiving the native tensor
       batch_size=32,
       val_size=0.1,
       seed=42,
   )
   datamodule.setup("fit")
   batch = next(iter(datamodule.train_dataloader()))
   images = batch["inputs"]["x"]
   concepts = batch["concepts"]["c"]

By default, the validation set consists of 10% of the patients of the official
training CSV, and all samples of a patient are in the same split. An integer
``val_size`` is a number of patients. With ``val_size=0``, the entire training CSV
is used for training and ``val_dataloader()`` returns ``None``. The test split is
the official test CSV. As in every
:class:`~torch_concepts.data.base.ConceptDataModule`, the last incomplete training
batch is dropped. A custom ``splitter`` replaces the default split, and
``max_samples`` subsamples across all splits. The same ``transform`` is applied in
every split.

According to Lee et al., mass and calcification cases were split separately, with
approximately 20% of the cases assigned to testing, stratified by assessment.

One sample is one row of the CSV, which describes one abnormality in one view of a
breast. The same abnormality can appear in the craniocaudal (CC) view, in the
mediolateral oblique (MLO) view, or in both, and a mammogram can show several
abnormalities. All rows are kept. With ``image_type="full"``, several samples can
therefore have the same image and different annotations. ``patient_id`` is the
identifier in the CSV, which can differ from the PatientID of the DICOM header.

``sample_id`` joins the abnormality type, official split, patient ID, laterality,
view, abnormality ID, and a zero-based counter for rows that agree on all of these.
``source_row`` is the zero-based row of the CSV. To group samples by patient, use
the patient ID; by breast, the patient ID and laterality; by abnormality across
views, the patient ID, laterality, abnormality type, and abnormality ID; by
mammogram, the reference to the full image. The abnormality ID alone is not
unique. Masses and calcifications have different descriptors and are loaded as
separate datasets.

Image products and transforms
-----------------------------

``image_type`` selects one of three images for each sample:

.. list-table::
   :header-rows: 1

   * - image_type
     - CSV column
     - Image
   * - full
     - image file path
     - Full mammogram
   * - cropped
     - cropped image file path
     - Crop to the bounding rectangle of the region of interest (ROI) of the abnormality
   * - mask
     - ROI mask file path
     - Binary ROI mask at the resolution of the mammogram

The crops and masks are those released by the authors. According to Lee et al.,
the segmentation of the ROIs was improved with respect to DDSM for masses only.

Each image is a ``float32`` tensor of shape ``(1, H, W)``, which represents the
stored 16-bit integers exactly. The pixels of MONOCHROME2 images are unchanged.
MONOCHROME1 images, in which higher values are darker, are inverted as
``low + high - pixel``. Here ``low`` and ``high`` are the ends of the range given by
the DICOM attributes ``BitsStored`` and ``PixelRepresentation``, which do not depend
on the content of the image. The rescaling and windowing parameters of the DICOM
header are not applied. The masks keep their stored values, without thresholding or
division by 255. Color and multiframe images raise errors.

``transform`` receives this grayscale tensor. Use it for resizing, padding,
normalization, and conversion to three channels. It is not applied when the inputs
are precomputed embeddings.

Annotations and source metadata
-------------------------------

All columns of the CSV are available in ``metadata``. Their names are trimmed and
lowercased, with whitespace replaced by underscores, and their values are the
original strings. ``metadata`` also contains ``split``, ``source_csv``,
``source_row``, ``sample_id``, and ``resolved_image_path``, the local path of the
selected image. Its rows correspond to the samples, also after subsampling with
``max_samples``.

The first four concepts are categorical, with the following states:

.. list-table::
   :header-rows: 1

   * - Concept
     - Ordered states
   * - breast_density
     - 1, 2, 3, 4, 0
   * - assessment
     - 0, 1, 2, 3, 4, 5
   * - subtlety
     - 0, 1, 2, 3, 4, 5
   * - pathology
     - BENIGN, BENIGN_WITHOUT_CALLBACK, MALIGNANT

The value of a categorical concept is the zero-based index of its state in this
order. Density states 1–4 describe increasing breast density. Density ``0`` occurs
in the calcification test CSV only. Its meaning is not documented, and it is kept as
a fifth state (index 4). Subtlety ranges from 1 to 5 according to Lee et al., but
the CSVs also contain ``0``. Blank cells give NaN, and unexpected states raise
errors.

The categorical concepts are followed by the descriptors of the selected
abnormality type. Each descriptor has one binary concept per state, named
``descriptor.STATE``, in this order:

* ``mass_shape``: N/A, ARCHITECTURAL_DISTORTION, ASYMMETRIC_BREAST_TISSUE,
  FOCAL_ASYMMETRIC_DENSITY, IRREGULAR, LOBULATED, LYMPH_NODE, OVAL, ROUND.
* ``mass_margin``: N/A, CIRCUMSCRIBED, ILL_DEFINED, MICROLOBULATED, OBSCURED,
  SPICULATED.
* ``calcification_type``: N/A, AMORPHOUS, COARSE, DYSTROPHIC, EGGSHELL,
  FINE_LINEAR_BRANCHING, LARGE_RODLIKE, LUCENT_CENTER, LUCENT_CENTERED,
  MILK_OF_CALCIUM, PLEOMORPHIC, PUNCTATE, ROUND_AND_REGULAR, SKIN, VASCULAR.
* ``calcification_distribution``: N/A, CLUSTERED, DIFFUSELY_SCATTERED, LINEAR,
  REGIONAL, SEGMENTAL.

In the CSV, hyphens separate the states of a descriptor. For example,
``OVAL-LOBULATED`` sets the indicators of both states to 1 and the other indicators
of the descriptor to 0. Repeated states, as in ``REGIONAL-REGIONAL``, count once.
The spellings of the CSV are kept, so ``LUCENT_CENTER`` and ``LUCENT_CENTERED`` are
separate concepts. The states are those found in the four official CSVs and in the
`TFDS version of the dataset
<https://github.com/tensorflow/datasets/tree/master/tensorflow_datasets/image_classification>`_.

A descriptor recorded as ``N/A`` sets its ``N/A`` indicator to 1 and its other
indicators to NaN. A blank descriptor sets all its indicators to NaN. For any other
value, the ``N/A`` indicator is 0. Unknown states, or ``N/A`` combined with other
states, raise errors.

There are 19 concepts for masses and 25 for calcifications. ``concept_subset``
selects concepts by name or by group, in the requested order. The available groups
are ``density`` (the concept ``breast_density``), one group per descriptor with all
its indicators, and ``radiological``, with all concepts except ``pathology``.

Known source discrepancies
--------------------------

The official TCIA CSVs, as of 11 October 2026, contain the following numbers of
rows and of distinct entities:

.. list-table:: Contents of the CSVs
   :header-rows: 1

   * - Selection
     - Rows (samples)
     - Patients
     - Full mammograms (patient, laterality, view)
     - Abnormalities across views
     - Rows with a mammogram already listed
   * - Mass train
     - 1318
     - 691
     - 1231
     - 782
     - 87
   * - Mass test
     - 378
     - 201
     - 361
     - 223
     - 17
   * - Calcification train
     - 1546
     - 602
     - 1227
     - 856
     - 319
   * - Calcification test
     - 326
     - 151
     - 284
     - 189
     - 42

The numbers of rows with pathology BENIGN/BENIGN_WITHOUT_CALLBACK/MALIGNANT
are 577/104/637 (mass train), 194/37/147 (mass test), 528/474/544
(calcification train), and 130/67/129 (calcification test). In the same order of
CSVs, the numbers of rows with density 1/2/3/4/0 are 287/585/337/109/0,
50/172/112/44/0, 175/501/539/331/0, and 24/115/115/70/2. No descriptor cells are
blank. The numbers of ``N/A`` values for shape/margin are 4/43 in mass train and 0/17
in mass test. For type/distribution, they are 20/376 in calcification train and 4/63
in calcification test.

These numbers differ in part from those published by Lee et al. The paper reports
753 calcification cases and 891 mass cases. Its Table 3 reports 856/189
abnormalities for calcification train/test and 748/222 for mass train/test. The
numbers of abnormalities in the CSVs agree for calcifications, but are larger for
masses, by 34 (train) and 1 (test). The mass test CSV has 201 patients, while the
paper reports 200 cases. The CSVs do not indicate how the cases of the paper
correspond to patients and abnormalities, so these differences cannot be resolved.

No two rows of a CSV agree on patient, laterality, view, and abnormality ID. Within
an abnormality type, no patient is in both the train and the test CSV. For three
abnormalities of each type, the pathology differs between rows. The loader keeps
all rows and their annotations as released.

The numbers above were computed from the CSVs only, and the images were not
checked. The `TFDS loader
<https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/image_classification/cbis_ddsm.py>`_
reports that crops and masks appear to be exchanged in many rows and that some masks
and mammograms have different dimensions. The dataset does not detect or correct such
rows, so inspect the images if your experiment depends on them. The `tools used by
the authors to process DDSM <https://github.com/fjeg/ddsm_tools>`_ are also
available.

Preprocessing for experiments
-----------------------------

The dataset returns the images and annotations as released. Published experiments
on CBIS-DDSM often apply further steps, such as merging the two benign pathology
states, remapping the density states, normalizing the crops, padding them to
squares, or cross-validation by patient. Implement the image processing in
``transform``, the splits in a custom ``splitter``, and the changes to the
annotations in your own code.

The example :doc:`/auto_examples/data/07_cbis_ddsm` trains a concept bottleneck
model on the mass crops. It uses breast density and subtlety as concepts and
predicts the three pathology states, with a fine-tuned ResNet-18 as backbone and the
official train/test split.
