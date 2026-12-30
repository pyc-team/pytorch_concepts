"""Annotators: every score must land on the right sample row and concept column.

No weights are downloaded: ``from_pretrained`` is monkeypatched to return
either deterministic stubs (exact expected scores) or tiny randomly
initialised models built from a config (the real transformers code paths).
"""
import collections
import pickle
import sys
import types

import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import TensorDataset

from torch_concepts import Annotations
from torch_concepts.data.base.dataset import ConceptDataset
from torch_concepts.data.generation.annotators import (
    CLIPAnnotator,
    CXRCLIPAnnotator,
    RandomAnnotator,
)
from torch_concepts.data.generation.annotators.clip import resolve_device

transformers = pytest.importorskip("transformers")

# The stub tokenizer maps a prompt to the first of these words it contains.
KEYWORDS = ["big", "square", "red", "round"]
# big (binary), shape (categorical: square, round), red (binary)
CONCEPTS = Annotations(labels=["big", "shape", "red"],
                       states=[["0"], ["square", "round"], ["0"]],
                       types=["binary", "categorical", "binary"])
# Flattened columns: big, shape=square, shape=round, red.
COLUMNS = [KEYWORDS.index(word) for word in ["big", "square", "round", "red"]]


def accelerators():
    found = ["cuda"] if torch.cuda.is_available() else []
    return found + (["mps"] if torch.backends.mps.is_available() else [])


# ------------------------------------------------------------------ stubs


class StubProcessor:
    """Text -> index of its keyword; images are stacked as they are."""

    def __init__(self):
        self.texts, self.image_kwargs = [], []

    def __call__(self, text=None, images=None, return_tensors=None, padding=None, **kwargs):
        if text is not None:
            self.texts.append(list(text))
            ids = [next(i for i, word in enumerate(KEYWORDS) if word in t) for t in text]
            return {"input_ids": torch.tensor(ids)}
        self.image_kwargs.append(kwargs)
        return {"pixel_values": torch.stack([torch.as_tensor(image).float() for image in images])}


class StubCLIP(nn.Module):
    """Text features: a scaled one-hot of the keyword. Image features: the raw
    (unnormalised) image vector, so a score is the cosine of the two."""

    def __init__(self):
        super().__init__()
        self.offset = nn.Parameter(torch.zeros(()))

    def get_text_features(self, input_ids):
        return 3 * F.one_hot(input_ids, len(KEYWORDS)).float() + self.offset

    def get_image_features(self, pixel_values):
        return pixel_values.flatten(1) + self.offset


@pytest.fixture
def stub_clip(monkeypatch):
    """Build a CLIPAnnotator over the stubs; returns (annotator, processor)."""
    def build(**kwargs):
        processor, model = StubProcessor(), StubCLIP().train()
        monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda name, **kw: processor)
        monkeypatch.setattr(transformers.AutoModel, "from_pretrained", lambda name, **kw: model)
        return CLIPAnnotator(model_name="stub", **{"device": "cpu", **kwargs}), processor
    return build


def images(n=7, seed=0):
    """Positive image vectors, one per sample."""
    return torch.rand(n, len(KEYWORDS), generator=torch.Generator().manual_seed(seed)) + 0.1


# ------------------------------------------------------------ CLIP, stubs


@pytest.mark.parametrize("batch_size", [1, 3, 64])
def test_scores_are_cosines_aligned_with_rows_and_flattened_states(stub_clip, batch_size):
    x = images()
    annotator, _ = stub_clip(batch_size=batch_size)
    assert not annotator.model.training  # dropout would make scores random
    scores = annotator.annotate(ConceptDataset(x), CONCEPTS)
    torch.testing.assert_close(scores.tensor, F.normalize(x, dim=1)[:, COLUMNS])
    assert scores.annotations is CONCEPTS and scores.tensor.device.type == "cpu"


@pytest.mark.parametrize("make_dataset", [
    lambda x: ConceptDataset(x),                          # {"inputs": {"x": ...}}
    lambda x: [{"x": row} for row in x],                 # {"x": ...}
    lambda x: TensorDataset(x, torch.zeros(len(x))),     # (x, y)
    lambda x: list(x),                                   # the image itself
], ids=["concept-dataset", "dict", "tuple", "raw"])
def test_default_input_getter_reads_common_sample_formats(stub_clip, make_dataset):
    x = images(5)
    scores = stub_clip(batch_size=2)[0].annotate(make_dataset(x), CONCEPTS)
    torch.testing.assert_close(scores.tensor, F.normalize(x, dim=1)[:, COLUMNS])


@pytest.mark.parametrize("kwargs, expected", [
    ({}, [["big"], ["shape square"], ["shape round"], ["red"]]),
    ({"prompt_template": "a photo of {}"},
     [["a photo of big"], ["a photo of shape square"], ["a photo of shape round"], ["a photo of red"]]),
    ({"prompt_template": ["a {}", "the {}"]},
     [["a big", "the big"], ["a shape square", "the shape square"],
      ["a shape round", "the shape round"], ["a red", "the red"]]),
    ({"prompt_template": lambda c: [c, f"no {c}"]},
     [["big", "no big"], ["shape square", "no shape square"],
      ["shape round", "no shape round"], ["red", "no red"]]),
    ({"prompt_template": lambda c: f"<{c}>",
      "binary_prompt_formatter": lambda name: f"{name} thing",
      "state_prompt_formatter": lambda name, state: f"{state} {name}"},
     [["<big thing>"], ["<square shape>"], ["<round shape>"], ["<red thing>"]]),
])
def test_one_text_prompt_group_per_column(stub_clip, kwargs, expected):
    annotator, processor = stub_clip(**kwargs)
    annotator.annotate(ConceptDataset(images(2)), CONCEPTS)
    assert processor.texts == expected


def test_several_templates_average_their_normalised_text_features(stub_clip):
    # "red" and the placeholder-free "big": the red column mixes both directions
    annotator, _ = stub_clip(prompt_template=["{}", "big"])
    x = images(4)
    scores = annotator.annotate(ConceptDataset(x), Annotations(labels=["red"], cardinalities=[1]))
    unit = F.normalize(x, dim=1)
    torch.testing.assert_close(scores.tensor[:, 0], (unit[:, 2] + unit[:, 0]) / 2 ** 0.5)


@pytest.mark.parametrize("image, rescaled", [
    (torch.rand(4), True),                                # float in [0, 1]
    (torch.rand(4) * 255, False),                         # float, unscaled
    ((torch.rand(4) * 255).to(torch.uint8), False),       # uint8
    (torch.tensor([-0.5, 0.0, 0.2, 0.4]), False),          # normalised elsewhere
])
def test_images_already_in_unit_range_are_not_divided_by_255_again(stub_clip, image, rescaled):
    annotator, processor = stub_clip()
    annotator.annotate([image, image.clone()], Annotations(labels=["red"], cardinalities=[1]))
    assert processor.image_kwargs == [{"do_rescale": False} if rescaled else {}]


def test_empty_dataset_gives_an_empty_score_matrix(stub_clip):
    scores = stub_clip()[0].annotate([], CONCEPTS)
    assert scores.shape == (0, CONCEPTS.size)


@pytest.mark.parametrize("concepts, error", [
    (Annotations(labels=[], cardinalities=[]), ValueError),
    (["big", "red"], TypeError),
])
def test_invalid_concept_axis_is_rejected(stub_clip, concepts, error):
    with pytest.raises(error, match="concept"):
        stub_clip()[0].annotate(ConceptDataset(images(2)), concepts)


@pytest.mark.parametrize("tqdm_installed", [True, False])
def test_progress_bars_do_not_change_scores(stub_clip, monkeypatch, capsys, tqdm_installed):
    if not tqdm_installed:
        monkeypatch.setitem(sys.modules, "tqdm", None)
    x = images(5)
    quiet = stub_clip(batch_size=2)[0].annotate(ConceptDataset(x), CONCEPTS)
    loud = stub_clip(batch_size=2, show_progress=True)[0].annotate(ConceptDataset(x), CONCEPTS)
    torch.testing.assert_close(loud.tensor, quiet.tensor)
    assert ("CLIP image annotation" in capsys.readouterr().err) == tqdm_installed


def test_missing_transformers_is_reported_with_the_fix(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError, match="pip install transformers"):
        CLIPAnnotator(device="cpu")


@pytest.mark.parametrize("cuda, mps, requested, expected", [
    (True, True, None, "cuda"),
    (False, True, None, "mps"),
    (False, False, None, "cpu"),
    (True, True, "cpu", "cpu"),
])
def test_device_prefers_cuda_then_mps_then_cpu(monkeypatch, cuda, mps, requested, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert resolve_device(requested) == torch.device(expected)


# ------------------------------------------------- CLIP, tiny real model


class TinyProcessor:
    """A real CLIPImageProcessor (8x8 crops) with a word-hash tokenizer."""

    def __init__(self):
        self.images = transformers.CLIPImageProcessor(
            size={"shortest_edge": 8}, crop_size={"height": 8, "width": 8})
        self.pixels = []

    def __call__(self, text=None, images=None, return_tensors=None, padding=None, **kwargs):
        if text is not None:
            ids = [[48] + [sum(map(ord, w)) % 47 + 1 for w in t.split()] + [49] for t in text]
            width = max(map(len, ids))
            return {"input_ids": torch.tensor([row + [0] * (width - len(row)) for row in ids]),
                    "attention_mask": torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in ids])}
        out = self.images(images=images, return_tensors=return_tensors, **kwargs)
        self.pixels.append(out["pixel_values"])
        return out


@pytest.fixture
def tiny_clip(monkeypatch):
    def build(**kwargs):
        torch.manual_seed(0)
        config = transformers.CLIPConfig(
            text_config=dict(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                             num_attention_heads=2, max_position_embeddings=16,
                             bos_token_id=48, eos_token_id=49, pad_token_id=0),
            vision_config=dict(image_size=8, patch_size=4, hidden_size=16, intermediate_size=32,
                               num_hidden_layers=1, num_attention_heads=2),
            projection_dim=8)
        processor, model = TinyProcessor(), transformers.CLIPModel(config)
        monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda name, **kw: processor)
        monkeypatch.setattr(transformers.AutoModel, "from_pretrained", lambda name, **kw: model)
        return CLIPAnnotator(model_name="tiny", **{"device": "cpu", **kwargs}), processor
    return build


def test_real_clip_scores_do_not_depend_on_batching(tiny_clip):
    dataset = ConceptDataset(torch.rand(6, 3, 12, 10, generator=torch.Generator().manual_seed(0)))
    one = tiny_clip(batch_size=1, prompt_template="a photo of {}")[0].annotate(dataset, CONCEPTS)
    all_ = tiny_clip(batch_size=64, prompt_template="a photo of {}")[0].annotate(dataset, CONCEPTS)
    torch.testing.assert_close(one.tensor, all_.tensor, atol=1e-5, rtol=1e-5)
    assert one.shape == (6, CONCEPTS.size) and one.tensor.abs().max() <= 1 + 1e-6
    assert one.tensor.std(0).min() > 0  # scores do vary with the image


def test_real_processor_sees_the_same_pixels_whatever_the_image_format(tiny_clip):
    unit = torch.randint(0, 256, (3, 12, 10), generator=torch.Generator().manual_seed(1)).float() / 255
    as_uint8 = (unit * 255).round().to(torch.uint8)
    formats = [unit, as_uint8, unit * 255, Image.fromarray(as_uint8.permute(1, 2, 0).numpy())]
    annotator, processor = tiny_clip(batch_size=1)
    annotator.annotate(formats, Annotations(labels=["red"], cardinalities=[1]))
    assert len(processor.pixels) == len(formats)
    # Resizing on the uint8 grid moves a few pixels by ~0.04; dividing a [0, 1]
    # image by 255 twice would move every pixel by ~2 (normalised units).
    for pixels in processor.pixels[1:]:
        torch.testing.assert_close(pixels, processor.pixels[0], atol=0.1, rtol=0)


@pytest.mark.parametrize("device", accelerators())
def test_accelerator_scores_come_back_on_cpu_and_match(tiny_clip, device):
    dataset = ConceptDataset(torch.rand(4, 3, 8, 8))
    on_cpu = tiny_clip()[0].annotate(dataset, CONCEPTS)
    annotator = tiny_clip(device=device)[0]
    assert next(annotator.model.parameters()).device.type == device
    on_device = annotator.annotate(dataset, CONCEPTS)
    assert on_device.tensor.device.type == "cpu"
    torch.testing.assert_close(on_device.tensor, on_cpu.tensor, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------- CXR-CLIP


VOCAB = {w: i for i, w in enumerate(
    "[PAD] [UNK] [CLS] [SEP] [MASK] a chest x - ray with pleural line effusion no".split())}


class TinyImageEncoder(nn.Module):
    """Stands in for ResNet-50: records its input, outputs 2048 features."""

    def __init__(self):
        super().__init__()
        self.head = nn.Linear(3, 2048)
        self.seen = []

    def forward(self, pixels):
        self.seen.append(pixels)
        return self.head(pixels.mean((2, 3)))


def cxr_modules(seed):
    torch.manual_seed(seed)
    image = TinyImageEncoder()
    image.fc = nn.Identity()
    text = transformers.BertModel(transformers.BertConfig(
        vocab_size=len(VOCAB), hidden_size=768, num_hidden_layers=1, num_attention_heads=12,
        intermediate_size=16, max_position_embeddings=32))
    return image, text


class DictConfig:  # pickled under omegaconf.*, as the official training config
    __module__ = "omegaconf.dictconfig"


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """A file in the official layout: weights nested one level deeper, unused
    entries, and an OmegaConf config. Returns (path, the weights it holds)."""
    image, text = cxr_modules(seed=1)
    trained = nn.ModuleDict({"image_encoder": image, "text_encoder": text,
                             "image_projection": nn.Linear(2048, 512),
                             "text_projection": nn.Linear(768, 512)})
    weights = {key: value.clone() for key, value in trained.state_dict().items()}
    nested = collections.OrderedDict(
        (key.replace(".", ".inner.", 1), value) for key, value in weights.items())
    nested.update({"logit_scale": torch.tensor(4.6), "image_encoder.resnet.fc.weight": torch.zeros(1),
                   "image_encoder.resnet.fc.bias": torch.zeros(1),
                   "text_encoder.model.embeddings.position_ids": torch.arange(32)[None]})
    config = DictConfig()
    config.optim = collections.defaultdict(list, lr=[1e-4])
    path = tmp_path_factory.mktemp("cxr") / "r50_tiny.tar"
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "omegaconf", types.ModuleType("omegaconf"))
        dictconfig = types.ModuleType("omegaconf.dictconfig")
        dictconfig.DictConfig = DictConfig
        mp.setitem(sys.modules, "omegaconf.dictconfig", dictconfig)
        torch.save({"model": nested, "config": config}, path)
    return path, weights


@pytest.fixture
def cxr(monkeypatch, checkpoint):
    """Build a CXRCLIPAnnotator whose encoders start from other weights (seed 2)."""
    import torchvision.models
    path, _ = checkpoint
    image, text = cxr_modules(seed=2)
    monkeypatch.setattr(torchvision.models, "resnet50", lambda: image)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda name, **kw: transformers.BertTokenizer(vocab=VOCAB))
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", lambda name, **kw: text)
    return lambda **kwargs: CXRCLIPAnnotator(checkpoint=path, **{"device": "cpu", **kwargs})


def test_cxr_checkpoint_weights_replace_the_initial_ones(cxr, checkpoint):
    annotator = cxr()
    loaded = annotator.model.state_dict()
    assert loaded.keys() == checkpoint[1].keys()
    for key, value in checkpoint[1].items():
        torch.testing.assert_close(loaded[key], value, msg=key)
    assert not annotator.model.training


@pytest.mark.usefixtures("cxr")
def test_cxr_checkpoint_with_a_foreign_global_is_refused(tmp_path):
    path = tmp_path / "evil.tar"
    torch.save({"model": {}, "payload": RandomAnnotator(seed=0)}, path)
    with pytest.raises(pickle.UnpicklingError, match="RandomAnnotator"):
        CXRCLIPAnnotator(checkpoint=path, device="cpu")


def test_cxr_text_features_pool_the_sep_token_whatever_the_padding(cxr):
    annotator = cxr()
    texts = ["effusion", "a chest x - ray with pleural line", "no effusion"]
    with torch.no_grad():
        batched = annotator.encode_texts(texts)
        for row, text in zip(batched, texts):
            tokens = annotator.tokenizer([text], return_tensors="pt")  # unpadded: [SEP] is last
            hidden = annotator.model["text_encoder"](**tokens).last_hidden_state[0, -1]
            expected = F.normalize(annotator.model["text_projection"](hidden), dim=-1)
            torch.testing.assert_close(row, expected, atol=1e-5, rtol=1e-5)


def gray(seed=0, size=(40, 60)):
    """A one-channel float image on the uint8 grid, so every format is exact."""
    return torch.randint(0, 256, (1, *size), generator=torch.Generator().manual_seed(seed)).float() / 255


def test_cxr_image_formats_reach_the_encoder_as_the_same_pixels(cxr):
    annotator = cxr()
    g = gray()
    u8 = (g * 255).round().to(torch.uint8)
    formats = [g, g.expand(3, -1, -1), u8, u8.expand(3, -1, -1),
               Image.fromarray(u8[0].numpy()),
               Image.fromarray(u8.expand(3, -1, -1).permute(1, 2, 0).numpy())]
    with torch.no_grad():
        annotator.encode_images(formats)
    pixels = annotator.model["image_encoder"].seen[-1]
    assert pixels.shape == (len(formats), 3, 224, 224)
    for other in pixels[1:]:
        torch.testing.assert_close(other, pixels[0], atol=1e-5, rtol=0)


def test_cxr_images_are_center_cropped_and_imagenet_normalised(cxr):
    annotator = cxr()
    image = torch.zeros(1, 100, 300)
    image[:, :, 100:200] = 1.0  # bright middle third, wider than tall
    annotator.encode_images([image])
    pixels = annotator.model["image_encoder"].seen[-1][0]
    mean, std = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
    centre = pixels[:, 12:-12, 12:-12]  # away from the resize blur at the crop's edges
    torch.testing.assert_close(centre, ((1 - mean) / std)[:, None, None].expand_as(centre))


def test_cxr_unsupported_integer_depth_is_refused(cxr):
    with pytest.raises(TypeError, match="float"):
        cxr().encode_images([(gray() * 4095).to(torch.int16)])


@pytest.mark.parametrize("batch_size", [1, 4])
def test_cxr_annotation_scores_every_image_against_every_concept(cxr, batch_size):
    dataset = ConceptDataset(torch.cat([gray(seed) for seed in range(5)])[:, None])
    concepts = Annotations(labels=["pleural line", "effusion"], states=[["0"], ["no", "a"]],
                           types=["binary", "categorical"])
    reference = cxr(batch_size=5).annotate(dataset, concepts)
    scores = cxr(batch_size=batch_size).annotate(dataset, concepts)
    assert scores.shape == (5, 3) and scores.annotations is concepts
    torch.testing.assert_close(scores.tensor, reference.tensor, atol=1e-5, rtol=1e-5)


# ------------------------------------------------------------------ random


def test_random_scores_cover_every_state_column_and_are_seeded():
    dataset = ConceptDataset(torch.zeros(9, 1))
    state = torch.random.get_rng_state()
    first = RandomAnnotator(seed=3).annotate(dataset, CONCEPTS)
    assert torch.equal(torch.random.get_rng_state(), state)  # global RNG untouched
    assert first.shape == (9, CONCEPTS.size) and first.annotations is CONCEPTS
    assert 0 <= first.tensor.min() and first.tensor.max() < 1
    torch.testing.assert_close(RandomAnnotator(seed=3).annotate(dataset, CONCEPTS).tensor, first.tensor)
    assert not torch.equal(RandomAnnotator(seed=4).annotate(dataset, CONCEPTS).tensor, first.tensor)


def test_unseeded_random_scores_follow_the_global_rng():
    dataset = ConceptDataset(torch.zeros(4, 1))
    torch.manual_seed(0)
    first = RandomAnnotator().annotate(dataset, CONCEPTS)
    second = RandomAnnotator().annotate(dataset, CONCEPTS)
    torch.manual_seed(0)
    assert torch.equal(RandomAnnotator().annotate(dataset, CONCEPTS).tensor, first.tensor)
    assert not torch.equal(second.tensor, first.tensor)
