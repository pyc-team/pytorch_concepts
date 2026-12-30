"""Comprehensive tests for Variable, ConceptVariable, and EmbeddingVariable."""
import math
import copy
import pytest
import torch

from torch_concepts.nn.modules.mid.variable import (
    Variable,
    ConceptVariable,
    EmbeddingVariable,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_concept(name="c", **kwargs):
    kwargs.setdefault("type", "binary")
    kwargs.setdefault("size", 1)
    return ConceptVariable(name, **kwargs)


def _make_embedding(name="e", **kwargs):
    kwargs.setdefault("size", 4)
    return EmbeddingVariable(name, **kwargs)


# ===========================================================================
# 1. String-path construction (single variable)
# ===========================================================================

class TestVariableStrPath:
    def test_str_returns_single_instance(self):
        v = ConceptVariable("x", type="binary", size=1)
        assert isinstance(v, Variable)
        assert not isinstance(v, list)

    def test_name_stored(self):
        v = ConceptVariable("my_var", type="continuous", size=3)
        assert v.name == "my_var"

    def test_type_stored(self):
        v = ConceptVariable("c", type="categorical", size=3)
        assert v.type == "categorical"

    def test_size_from_size_kwarg(self):
        v = ConceptVariable("c", type="continuous", size=5)
        assert v.size == 5
        assert v.shape == torch.Size([5])

    def test_size_from_shape_kwarg(self):
        v = ConceptVariable("c", type="continuous", shape=(3, 2))
        assert v.shape == torch.Size([3, 2])
        assert v.size == 6

    def test_default_size_is_1(self):
        v = ConceptVariable("c", type="binary")
        assert v.size == 1
        assert v.shape == torch.Size([1])

    def test_shape_and_size_mutually_exclusive(self):
        with pytest.raises(ValueError, match="mutually exclusive"):
            ConceptVariable("c", type="continuous", shape=(2,), size=2)

    def test_size_must_be_positive_int(self):
        with pytest.raises(ValueError):
            ConceptVariable("c", type="continuous", size=0)
        with pytest.raises(ValueError):
            ConceptVariable("c", type="continuous", size=-1)

    def test_shape_must_be_nonempty(self):
        with pytest.raises(ValueError):
            ConceptVariable("c", type="continuous", shape=())

    def test_type_required(self):
        with pytest.raises(ValueError, match="`type` must be one of"):
            ConceptVariable("c", size=1)

    def test_embedding_type_defaults_to_continuous(self):
        assert EmbeddingVariable("e", size=4).type == "continuous"


# ===========================================================================
# 2. List-path construction (multiple variables)
# ===========================================================================

class TestVariableListPath:
    def test_list_returns_list(self):
        result = ConceptVariable(["a", "b", "c"], type="binary", size=1)
        assert isinstance(result, list)
        assert len(result) == 3

    def test_list_single_element_returns_list(self):
        result = ConceptVariable(["x"], type="continuous", size=2)
        assert isinstance(result, list)
        assert len(result) == 1
        assert isinstance(result[0], ConceptVariable)

    def test_list_names_assigned(self):
        result = ConceptVariable(["a", "b", "c"], type="continuous", size=1)
        assert [v.name for v in result] == ["a", "b", "c"]

    def test_list_single_type_broadcast(self):
        result = ConceptVariable(["a", "b"], type="binary", size=1)
        assert all(v.type == "binary" for v in result)

    def test_list_single_size_broadcast(self):
        result = ConceptVariable(["a", "b", "c"], type="continuous", size=7)
        assert all(v.size == 7 for v in result)

    def test_list_per_name_type(self):
        result = ConceptVariable(
            ["a", "b", "c"],
            type=["binary", "categorical", "continuous"],
            size=[1, 3, 2],
        )
        assert [v.type for v in result] == ["binary", "categorical", "continuous"]

    def test_list_per_name_size(self):
        result = ConceptVariable(
            ["a", "b", "c"],
            type="continuous",
            size=[1, 2, 4],
        )
        assert [v.size for v in result] == [1, 2, 4]

    def test_list_type_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            ConceptVariable(
                ["a", "b", "c"],
                type=["binary", "continuous"],  # 2, need 3
                size=1,
            )

    def test_list_size_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            ConceptVariable(
                ["a", "b"],
                type="continuous",
                size=[1, 2, 3],  # 3, need 2
            )

    def test_list_members_kwarg_raises(self):
        with pytest.raises(TypeError, match="members.*only valid with a single"):
            ConceptVariable(
                ["a", "b"],
                type="binary",
                size=1,
                members=["x", "y"],
            )

    def test_list_non_strings_raises(self):
        with pytest.raises(TypeError):
            ConceptVariable([1, 2], type="continuous", size=1)


# ===========================================================================
# 3. Plate (members=) construction
# ===========================================================================

class TestVariablePlate:
    def test_plate_returns_single_instance(self):
        v = ConceptVariable("concepts", members=["c1", "c2", "c3"], type="binary")
        assert isinstance(v, Variable)

    def test_plate_name_is_group_name(self):
        v = ConceptVariable("concepts", members=["c1", "c2"], type="binary")
        assert v.name == "concepts"

    def test_plate_members_stored(self):
        v = ConceptVariable("concepts", members=["c1", "c2", "c3"], type="binary")
        assert v.members == ["c1", "c2", "c3"]

    def test_plate_member_size_default_1(self):
        v = ConceptVariable("concepts", members=["c1", "c2"], type="binary")
        assert v.member_size == 1

    def test_plate_member_size_from_size_kwarg(self):
        v = ConceptVariable("concepts", members=["c1", "c2"], type="binary", size=2)
        assert v.member_size == 2
        assert v.size == 4  # 2 members * 2

    def test_plate_is_plate(self):
        v = ConceptVariable("concepts", members=["c1", "c2"], type="binary")
        assert v.is_plate is True

    def test_single_var_is_not_plate(self):
        v = ConceptVariable("c", type="binary", size=1)
        assert v.is_plate is False

    def test_plate_total_size(self):
        v = ConceptVariable("concepts", members=["c1", "c2", "c3"], type="binary")
        assert v.size == 3
        assert v.shape == torch.Size([3])

    def test_plate_total_size_multi_member(self):
        v = ConceptVariable("concepts", members=["c1", "c2"], type="binary", size=2)
        assert v.size == 4

    def test_plate_shape_and_members_exclusive(self):
        with pytest.raises(ValueError, match="mutually exclusive"):
            ConceptVariable("concepts", members=["c1"], type="binary", shape=(2,))

    def test_plate_duplicate_members_raises(self):
        with pytest.raises(ValueError, match="duplicate"):
            ConceptVariable("concepts", members=["c1", "c1"], type="binary")

    def test_plate_empty_members_raises(self):
        with pytest.raises(ValueError):
            ConceptVariable("concepts", members=[], type="binary")

    def test_plate_non_string_members_raises(self):
        with pytest.raises(ValueError):
            ConceptVariable("concepts", members=[1, 2], type="binary")

    def test_plate_type_required(self):
        with pytest.raises(ValueError, match="`type` must be one of"):
            ConceptVariable("x", members=["c1", "c2"])


# ===========================================================================
# 4. Properties: size, shape, is_plate, plate
# ===========================================================================

class TestVariableProperties:
    def test_size_scalar(self):
        v = ConceptVariable("c", type="continuous", size=5)
        assert v.size == 5

    def test_size_shape_product(self):
        v = ConceptVariable("c", type="continuous", shape=(2, 3))
        assert v.size == 6

    def test_is_plate_false_for_single(self):
        v = ConceptVariable("c", type="binary", size=1)
        assert v.is_plate is False

    def test_is_plate_true_for_plate(self):
        v = ConceptVariable("g", members=["a", "b"], type="binary")
        assert v.is_plate is True

    def test_plate_property_returns_self_for_non_plate(self):
        v = ConceptVariable("c", type="binary", size=1)
        assert v.plate is v

    def test_members_list_for_single(self):
        v = ConceptVariable("c", type="binary", size=1)
        assert v.members == ["c"]

    def test_member_size_for_single(self):
        v = ConceptVariable("c", type="binary", size=5)
        assert v.member_size == 5  # math.prod(shape)


# ===========================================================================
# 5. flat_columns and member() methods
# ===========================================================================

class TestVariableAddressing:
    def test_flat_columns_plate_member(self):
        v = ConceptVariable("g", members=["a", "b", "c"], type="binary")
        assert v.flat_columns("a") == [0]
        assert v.flat_columns("b") == [1]
        assert v.flat_columns("c") == [2]

    def test_flat_columns_multi_size_member(self):
        v = ConceptVariable("g", members=["a", "b"], type="binary", size=3)
        assert v.flat_columns("a") == [0, 1, 2]
        assert v.flat_columns("b") == [3, 4, 5]

    def test_flat_columns_member_subset(self):
        v = ConceptVariable("g", members=["a", "b", "c"], type="binary", size=2)
        assert v.flat_columns(["a", "c"]) == [0, 1, 4, 5]

    def test_flat_columns_single_var_is_every_column(self):
        v = ConceptVariable("c", type="binary", size=5)
        assert v.flat_columns("c") == [0, 1, 2, 3, 4]

    def test_flat_columns_unknown_raises(self):
        v = ConceptVariable("g", members=["a", "b"], type="binary")
        with pytest.raises(KeyError):
            v.flat_columns("MISSING")

    def test_member_returns_variable(self):
        plate = ConceptVariable("g", members=["a", "b"], type="binary")
        h = plate.member("a")
        assert isinstance(h, Variable)

    def test_member_name(self):
        plate = ConceptVariable("g", members=["a", "b"], type="binary")
        h = plate.member("a")
        assert h.name == "a"

    def test_member_plate_backref(self):
        plate = ConceptVariable("g", members=["a", "b"], type="binary")
        h = plate.member("a")
        assert h._plate is plate
        assert h.plate is plate

    def test_member_size(self):
        plate = ConceptVariable("g", members=["a", "b"], type="binary", size=2)
        h = plate.member("a")
        assert h.size == 2

    def test_member_unknown_raises(self):
        plate = ConceptVariable("g", members=["a", "b"], type="binary")
        with pytest.raises(KeyError):
            plate.member("MISSING")

    def test_plate_property_of_member_handle(self):
        plate = ConceptVariable("g", members=["a", "b"], type="binary")
        h = plate.member("a")
        assert h.plate is plate

    def test_plate_property_of_ordinary_var(self):
        v = ConceptVariable("c", type="binary", size=1)
        assert v.plate is v


# ===========================================================================
# 6. Subclass identity
# ===========================================================================

class TestVariableSubclasses:
    @pytest.mark.parametrize("names", ["v", ["a", "b"]])
    def test_bare_variable_cannot_be_instantiated(self, names):
        with pytest.raises(TypeError, match="Variable is abstract"):
            Variable(names, type="binary")

    @pytest.mark.parametrize("cls", [ConceptVariable, EmbeddingVariable])
    def test_handles_keep_the_class(self, cls):
        plate = cls("p", type="binary", members=["a", "b"])
        assert type(plate.member("a")) is cls
        assert type(plate.previous()) is cls

    def test_list_of_concept_variables_all_concept(self):
        vs = ConceptVariable(["a", "b"], type="binary", size=1)
        assert all(isinstance(v, ConceptVariable) for v in vs)

    def test_list_of_embedding_variables_all_embedding(self):
        vs = EmbeddingVariable(["e1", "e2"], size=4)
        assert all(isinstance(v, EmbeddingVariable) for v in vs)


# ===========================================================================
# 7. __repr__
# ===========================================================================

class TestVariableRepr:
    def test_repr_contains_name(self):
        v = ConceptVariable("my_concept", type="binary", size=1)
        assert "my_concept" in repr(v)

    def test_repr_contains_class_name(self):
        v = ConceptVariable("c", type="binary", size=1)
        assert "ConceptVariable" in repr(v)

    def test_repr_contains_type(self):
        v = ConceptVariable("c", type="binary", size=1)
        assert "type='binary'" in repr(v)

    def test_repr_contains_shape(self):
        v = ConceptVariable("c", type="binary", size=1)
        assert "1" in repr(v)

    def test_repr_shows_members_for_plate(self):
        v = ConceptVariable("g", members=["c1", "c2"], type="binary")
        r = repr(v)
        assert "members" in r
        assert "c1" in r
        assert "c2" in r

    def test_repr_no_members_for_single(self):
        v = ConceptVariable("c", type="binary", size=1)
        assert "members" not in repr(v)


# ===========================================================================
# 8. column_of works with tensor slicing
# ===========================================================================

class TestColumnSlicing:
    def test_column_slices_correct_values(self):
        plate = ConceptVariable("g", members=["a", "b", "c"], type="binary")
        B = 4
        t = torch.arange(B * 3, dtype=torch.float).reshape(B, 3)
        for i, name in enumerate(["a", "b", "c"]):
            col = t[..., plate.flat_columns(name)]
            assert col.shape == (B, 1)
            assert torch.allclose(col, t[:, i:i+1])

    def test_multisize_column_slices(self):
        plate = ConceptVariable("g", members=["a", "b"], type="continuous", size=3)
        B = 2
        t = torch.randn(B, 6)
        slice_a = t[..., plate.flat_columns("a")]
        slice_b = t[..., plate.flat_columns("b")]
        assert slice_a.shape == (B, 3)
        assert slice_b.shape == (B, 3)
        assert torch.allclose(torch.cat([slice_a, slice_b], dim=-1), t)
