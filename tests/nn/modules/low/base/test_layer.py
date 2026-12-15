"""Tests for torch_concepts.nn.modules.low.base.layer."""
import pytest
import torch
import torch.nn as nn

from torch_concepts.nn.modules.low.base.layer import BaseConceptLayer
from torch_concepts.nn import LinearConceptToConcept, MixConceptEmbeddingToConcept


# ---------------------------------------------------------------------------
# Helpers — concrete subclasses for testing
# ---------------------------------------------------------------------------

class _SimpleLayer(BaseConceptLayer):
    def __init__(self, out_concepts, in_concepts=None, in_embeddings=None):
        super().__init__(out_concepts=out_concepts,
                         in_concepts=in_concepts,
                         in_embeddings=in_embeddings)
        in_dim = (in_concepts or 0) + (in_embeddings or 0) or 1
        self.linear = nn.Linear(in_dim, out_concepts if isinstance(out_concepts, int) else 1)

    def forward(self, x):
        return torch.sigmoid(self.linear(x))


# ===========================================================================
# 1. Construction
# ===========================================================================

class TestBaseConceptLayerConstruction:
    def test_out_concepts_stored(self):
        layer = _SimpleLayer(out_concepts=5)
        assert layer.out_concepts == 5

    def test_in_concepts_default_none(self):
        layer = _SimpleLayer(out_concepts=5)
        assert layer.in_concepts is None

    def test_in_embeddings_default_none(self):
        layer = _SimpleLayer(out_concepts=5)
        assert layer.in_embeddings is None

    def test_all_dims_stored(self):
        layer = _SimpleLayer(out_concepts=5, in_concepts=10, in_embeddings=8)
        assert layer.out_concepts == 5
        assert layer.in_concepts == 10
        assert layer.in_embeddings == 8

    def test_is_nn_module(self):
        layer = _SimpleLayer(out_concepts=5)
        assert isinstance(layer, nn.Module)


# ===========================================================================
# 2. Abstract forward
# ===========================================================================

class TestBaseConceptLayerAbstract:
    def test_forward_raises_not_implemented(self):
        layer = BaseConceptLayer(out_concepts=5)
        with pytest.raises(NotImplementedError):
            layer(torch.randn(2, 5))

    def test_subclass_can_implement_forward(self):
        layer = _SimpleLayer(out_concepts=5, in_concepts=10)
        out = layer(torch.randn(3, 10))
        assert out.shape == (3, 5)

    def test_output_in_valid_range_for_sigmoid(self):
        layer = _SimpleLayer(out_concepts=3, in_concepts=4)
        out = layer(torch.randn(5, 4))
        assert (out >= 0).all() and (out <= 1).all()


# ===========================================================================
# 3. shape attributes
# ===========================================================================

class TestBaseConceptLayerShapes:
    def test_in_concepts_shape_is_int(self):
        layer = _SimpleLayer(out_concepts=5, in_concepts=10)
        assert layer.in_concepts_shape == 10

    def test_in_embeddings_shape_is_int(self):
        layer = _SimpleLayer(out_concepts=5, in_embeddings=8)
        assert layer.in_embeddings_shape == 8

    def test_out_concepts_shape_is_int(self):
        layer = _SimpleLayer(out_concepts=7)
        assert layer.out_concepts_shape == 7

    def test_in_concepts_shape_none_when_not_provided(self):
        layer = _SimpleLayer(out_concepts=5)
        assert layer.in_concepts_shape is None

    def test_in_embeddings_shape_none_when_not_provided(self):
        layer = _SimpleLayer(out_concepts=5)
        assert layer.in_embeddings_shape is None


# ===========================================================================
# 4. prune raises NotImplementedError
# ===========================================================================

class TestBaseConceptLayerPrune:
    def test_prune_raises(self):
        layer = _SimpleLayer(out_concepts=5, in_concepts=4)
        with pytest.raises(NotImplementedError):
            layer.prune(torch.ones(5))


# ===========================================================================
# 5. Gradient flow
# ===========================================================================

class TestBaseConceptLayerGradients:
    def test_gradient_flows_to_input(self):
        layer = _SimpleLayer(out_concepts=3, in_concepts=4)
        x = torch.randn(2, 4, requires_grad=True)
        loss = layer(x).sum()
        loss.backward()
        assert x.grad is not None

    def test_gradient_flows_to_weights(self):
        layer = _SimpleLayer(out_concepts=3, in_concepts=4)
        x = torch.randn(2, 4)
        loss = layer(x).sum()
        loss.backward()
        assert layer.linear.weight.grad is not None


# ===========================================================================
# 6. Encoder-style subclass (embedding → concept)
# ===========================================================================

class TestEncoderSubclass:
    def test_embedding_encoder_forward(self):
        class EmbEncoder(BaseConceptLayer):
            def __init__(self, in_emb, out_c):
                super().__init__(out_concepts=out_c, in_embeddings=in_emb)
                self.net = nn.Sequential(nn.Linear(in_emb, 64), nn.ReLU(), nn.Linear(64, out_c))

            def forward(self, embeddings):
                return self.net(embeddings)

        enc = EmbEncoder(in_emb=128, out_c=10)
        out = enc(torch.randn(4, 128))
        assert out.shape == (4, 10)
        assert enc.in_embeddings == 128
        assert enc.out_concepts == 10

    def test_encoder_has_no_in_concepts(self):
        class EmbEncoder(BaseConceptLayer):
            def __init__(self, in_emb, out_c):
                super().__init__(out_concepts=out_c, in_embeddings=in_emb)
            def forward(self, x):
                return x

        enc = EmbEncoder(in_emb=16, out_c=5)
        assert enc.in_concepts is None


# ===========================================================================
# 7. Predictor-style subclass (concept → label)
# ===========================================================================

class TestPredictorSubclass:
    def test_predictor_forward(self):
        class ConceptPredictor(BaseConceptLayer):
            def __init__(self, in_c, out_c):
                super().__init__(out_concepts=out_c, in_concepts=in_c)
                self.linear = nn.Linear(in_c, out_c)

            def forward(self, concepts):
                return self.linear(concepts)

        pred = ConceptPredictor(in_c=10, out_c=3)
        out = pred(torch.randn(4, 10))
        assert out.shape == (4, 3)

    def test_gradient_pipeline(self):
        class Enc(BaseConceptLayer):
            def __init__(self):
                super().__init__(out_concepts=10, in_embeddings=20)
                self.l = nn.Linear(20, 10)
            def forward(self, x):
                return self.l(x)

        class Pred(BaseConceptLayer):
            def __init__(self):
                super().__init__(out_concepts=5, in_concepts=10)
                self.l = nn.Linear(10, 5)
            def forward(self, c):
                return self.l(c)

        enc, pred = Enc(), Pred()
        x = torch.randn(2, 20, requires_grad=True)
        c = enc(x)
        y = pred(c)
        y.sum().backward()
        assert x.grad is not None
        assert enc.l.weight.grad is not None
        assert pred.l.weight.grad is not None


# ===========================================================================
# 8. annotate with explicit Annotations argument
# ===========================================================================

from torch_concepts import Annotations
from torch_concepts.tensor import AnnotatedTensor


class TestAnnotateMethod:
    def test_annotate_with_explicit_out_concepts(self):
        """annotate(x, ann) wraps x in AnnotatedTensor using given annotation."""
        layer = _SimpleLayer(out_concepts=3, in_concepts=4)
        x = torch.randn(2, 3)
        ann = Annotations(labels=['a', 'b', 'c'])
        result = layer.annotate(x, out_concepts=ann)
        assert isinstance(result, AnnotatedTensor)
        assert result.annotations.labels == ['a', 'b', 'c']

    def test_annotate_uses_stored_out_concepts(self):
        """annotate(x) uses self.out_concepts when it is an Annotations."""
        ann = Annotations(labels=['x', 'y', 'z'])
        layer = _SimpleLayer(out_concepts=ann)
        x = torch.randn(4, 3)
        result = layer.annotate(x)
        assert isinstance(result, AnnotatedTensor)

    def test_annotate_returns_plain_tensor_when_no_annotation(self):
        """annotate(x) returns plain tensor when out_concepts is an int."""
        layer = _SimpleLayer(out_concepts=3)
        x = torch.randn(2, 3)
        result = layer.annotate(x)
        assert isinstance(result, torch.Tensor)
        assert not isinstance(result, AnnotatedTensor)


# ---------------------------------------------------------------------------
# A layer built with annotations reads an annotated input by name
# ---------------------------------------------------------------------------

_NAMED = Annotations(labels=["color", "size"], cardinalities=[3, 1], types=["categorical", "binary"])
_TWO = Annotations(labels=["color", "shape"], cardinalities=[3, 2], types=["categorical", "categorical"])


class TestReadByName:
    def test_realigns_reordered_columns_and_selects_from_a_superset(self):
        layer = LinearConceptToConcept(in_concepts=_NAMED, out_concepts=1)
        x = torch.randn(4, 4)
        expected = layer(x)  # a plain tensor is read by position, as declared
        reordered = AnnotatedTensor(x[:, [3, 0, 1, 2]], _NAMED.subset(["size", "color"]))
        assert torch.allclose(layer(reordered), expected)
        superset = Annotations(labels=["shape", "color", "size"], cardinalities=[2, 3, 1],
                               types=["categorical", "categorical", "binary"])
        assert torch.allclose(layer(AnnotatedTensor(torch.cat([torch.randn(4, 2), x], 1), superset)), expected)

    @pytest.mark.parametrize("built, given, field", [
        (_NAMED, Annotations(labels=["color", "size"], cardinalities=[3, 1],
                             types=["categorical", "continuous"]), "types"),
        (_TWO, Annotations(labels=["color", "shape"], cardinalities=[2, 3],
                           types=["categorical", "categorical"]), "cardinalities"),
    ])
    def test_rejects_a_concept_with_another_type_or_cardinality(self, built, given, field):
        layer = LinearConceptToConcept(in_concepts=built, out_concepts=1)
        with pytest.raises(ValueError, match=field):
            layer(AnnotatedTensor(torch.randn(4, given.size), given))

    def test_plain_tensor_is_read_by_position_and_a_count_adds_no_hook(self):
        layer = LinearConceptToConcept(in_concepts=_NAMED, out_concepts=1)
        x = torch.randn(4, 4)
        assert torch.equal(layer(x), layer.predictor(x))
        assert not LinearConceptToConcept(in_concepts=4, out_concepts=1)._forward_pre_hooks

    def test_layer_pairing_concepts_with_embeddings_raises_on_another_order(self):
        ann = Annotations(labels=["a", "b", "c"], cardinalities=[1, 1, 1], types=["binary"] * 3)
        layer = MixConceptEmbeddingToConcept(in_concepts=ann, in_embeddings=4, out_concepts=1).eval()
        c, e = torch.rand(2, 3), torch.randn(2, 3, 4)
        assert torch.allclose(layer(concepts=AnnotatedTensor(c, ann), embeddings=e),
                              layer(concepts=c, embeddings=e))
        with pytest.raises(ValueError, match="pairs them with its embeddings"):
            layer(concepts=AnnotatedTensor(c[:, [2, 0, 1]], ann.subset(["c", "a", "b"])), embeddings=e)

    def test_an_equal_copy_reuses_the_check_but_a_changed_type_does_not(self, monkeypatch):
        import pickle
        layer = LinearConceptToConcept(in_concepts=_NAMED, out_concepts=1)
        x = torch.randn(4, 4)
        expected = layer(AnnotatedTensor(x, _NAMED))
        resolved = []
        original = Annotations.resolve
        monkeypatch.setattr(Annotations, "resolve", lambda self, *a, **k: resolved.append(1) or original(self, *a, **k))
        copy = pickle.loads(pickle.dumps(_NAMED))  # what a DataLoader worker sends with every batch
        assert torch.equal(layer(AnnotatedTensor(x, copy)), expected) and not resolved
        retyped = Annotations(labels=["color", "size"], cardinalities=[3, 1], types=["categorical", "continuous"])
        with pytest.raises(ValueError, match="types"):
            layer(AnnotatedTensor(x, retyped))

    def test_own_pre_hook_sees_the_annotated_input_only_with_prepend(self):
        layer = LinearConceptToConcept(in_concepts=_NAMED, out_concepts=1)
        seen = []
        layer.register_forward_pre_hook(lambda m, args: seen.append(type(args[0])))
        layer.register_forward_pre_hook(lambda m, args: seen.append(type(args[0])), prepend=True)
        layer(AnnotatedTensor(torch.randn(4, 4), _NAMED))
        assert seen == [AnnotatedTensor, torch.Tensor]

    def test_errors_print_a_bounded_preview_of_many_concepts(self):
        labels = [f"c{i}" for i in range(1000)]
        built = Annotations(labels=labels, cardinalities=[1] * 1000, types=["binary"] * 1000)
        given = Annotations(labels=labels, cardinalities=[1] * 1000, types=["binary"] * 999 + ["continuous"])
        layer = LinearConceptToConcept(in_concepts=built, out_concepts=1)
        with pytest.raises(ValueError, match="'c999' is 'continuous'") as error:
            layer(AnnotatedTensor(torch.randn(2, 1000), given))
        assert len(str(error.value)) < 300
        with pytest.raises(ValueError, match=r"more\)") as error:
            layer(AnnotatedTensor(torch.randn(2, 999), built.subset(labels[1:])))
        assert len(str(error.value)) < 300
