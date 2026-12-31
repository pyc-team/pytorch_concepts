import os
import tempfile
import unittest

import numpy as np
import pandas as pd
import pytest
import torch

from torch_concepts.annotations import Annotations
from torch_concepts.data.base.dataset import ConceptDataset
from torch_concepts.data.datasets.toy import ToyDataset
from torch_concepts.data.utils import (
    ensure_list,
    files_exist,
    parse_tensor,
    convert_precision,
    resolve_size,
    concat_datasets,
    colorize,
)


class TestEnsureListUnittest(unittest.TestCase):
    """Test suite for ensure_list utility function."""

    def test_list_remains_list(self):
        """Test that a list remains unchanged."""
        from torch_concepts.data.utils import ensure_list
        
        result = ensure_list([1, 2, 3])
        self.assertEqual(result, [1, 2, 3])
        
    def test_tuple_converts_to_list(self):
        """Test that a tuple is converted to list."""
        from torch_concepts.data.utils import ensure_list
        
        result = ensure_list((1, 2, 3))
        self.assertEqual(result, [1, 2, 3])
        self.assertIsInstance(result, list)
        
    def test_single_value_wraps_in_list(self):
        """Test that a single value is wrapped in a list."""
        from torch_concepts.data.utils import ensure_list
        
        result = ensure_list(5)
        self.assertEqual(result, [5])
        
        result = ensure_list(3.14)
        self.assertEqual(result, [3.14])
        
    def test_string_wraps_in_list(self):
        """Test that a string is wrapped (not converted to list of chars)."""
        from torch_concepts.data.utils import ensure_list
        
        result = ensure_list('hello')
        self.assertEqual(result, ['hello'])
        self.assertEqual(len(result), 1)
        
    def test_set_converts_to_list(self):
        """Test that a set is converted to list."""
        from torch_concepts.data.utils import ensure_list
        
        result = ensure_list({1, 2, 3})
        self.assertEqual(set(result), {1, 2, 3})
        self.assertIsInstance(result, list)
        
    def test_range_converts_to_list(self):
        """Test that a range is converted to list."""
        from torch_concepts.data.utils import ensure_list
        
        result = ensure_list(range(5))
        self.assertEqual(result, [0, 1, 2, 3, 4])
        
    def test_generator_converts_to_list(self):
        """Test that a generator is consumed and converted to list."""
        from torch_concepts.data.utils import ensure_list
        
        gen = (x * 2 for x in range(3))
        result = ensure_list(gen)
        self.assertEqual(result, [0, 2, 4])
        
    def test_numpy_array_converts_to_list(self):
        """Test that a numpy array is converted to list."""
        from torch_concepts.data.utils import ensure_list
        import numpy as np
        
        arr = np.array([1, 2, 3])
        result = ensure_list(arr)
        self.assertEqual(len(result), 3)
        self.assertIsInstance(result, list)
        
    def test_torch_tensor_converts_to_list(self):
        """Test that a torch tensor is converted to list."""
        from torch_concepts.data.utils import ensure_list
        
        tensor = torch.tensor([1, 2, 3])
        result = ensure_list(tensor)
        self.assertEqual(len(result), 3)
        self.assertIsInstance(result, list)
        
    def test_none_wraps_in_list(self):
        """Test that None is wrapped in a list."""
        from torch_concepts.data.utils import ensure_list
        
        result = ensure_list(None)
        self.assertEqual(result, [None])
        
    def test_nested_list_preserved(self):
        """Test that nested lists are preserved."""
        from torch_concepts.data.utils import ensure_list
        
        nested = [[1, 2], [3, 4]]
        result = ensure_list(nested)
        self.assertEqual(result, [[1, 2], [3, 4]])
        
    def test_dict_raises_error(self):
        """Test that a dict raises TypeError with helpful message."""
        from torch_concepts.data.utils import ensure_list
        
        with self.assertRaises(TypeError) as context:
            ensure_list({'a': 1, 'b': 2})
        
        self.assertIn('Cannot convert dict to list', str(context.exception))
        self.assertIn('keys', str(context.exception))
        self.assertIn('values', str(context.exception))
        
    def test_empty_list_remains_empty(self):
        """Test that an empty list remains empty."""
        from torch_concepts.data.utils import ensure_list
        
        result = ensure_list([])
        self.assertEqual(result, [])
        
    def test_empty_tuple_converts_to_empty_list(self):
        """Test that an empty tuple converts to empty list."""
        from torch_concepts.data.utils import ensure_list
        
        result = ensure_list(())
        self.assertEqual(result, [])


class TestEnsureList:
    """Test ensure_list function."""

    def test_list_input(self):
        """Test that lists remain unchanged."""
        result = ensure_list([1, 2, 3])
        assert result == [1, 2, 3]

    def test_tuple_input(self):
        """Test tuple conversion to list."""
        result = ensure_list((1, 2, 3))
        assert result == [1, 2, 3]

    def test_single_value(self):
        """Test single value wrapping."""
        result = ensure_list(5)
        assert result == [5]

    def test_string_input(self):
        """Test that strings are wrapped, not split."""
        result = ensure_list("hello")
        assert result == ["hello"]

    def test_dict_raises_error(self):
        """Test that dict conversion raises TypeError."""
        with pytest.raises(TypeError, match="Cannot convert dict to list"):
            ensure_list({'a': 1, 'b': 2})

    def test_set_input(self):
        """Test set conversion to list."""
        result = ensure_list({1, 2, 3})
        assert set(result) == {1, 2, 3}

    def test_numpy_array(self):
        """Test numpy array conversion."""
        arr = np.array([1, 2, 3])
        result = ensure_list(arr)
        assert result == [1, 2, 3]


class TestFilesExist:
    """Test files_exist function."""

    def test_existing_files(self):
        """Test with existing files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            file1 = os.path.join(tmpdir, "file1.txt")
            file2 = os.path.join(tmpdir, "file2.txt")

            with open(file1, 'w') as f:
                f.write("test")
            with open(file2, 'w') as f:
                f.write("test")

            assert files_exist([file1, file2]) is True

    def test_nonexistent_file(self):
        """Test with non-existent file."""
        result = files_exist(["/nonexistent/file.txt"])
        assert result is False

    def test_mixed_files(self):
        """Test with mix of existing and non-existent files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            existing = os.path.join(tmpdir, "exists.txt")
            with open(existing, 'w') as f:
                f.write("test")

            nonexisting = os.path.join(tmpdir, "does_not_exist.txt")
            assert files_exist([existing, nonexisting]) is False

    def test_empty_list(self):
        """Test with empty list (vacuous truth)."""
        assert files_exist([]) is True


class TestParseTensor:
    """Test parse_tensor function."""

    @pytest.mark.parametrize("make", [
        np.array, pd.DataFrame, lambda v: torch.tensor(v, dtype=torch.float64),
    ], ids=["numpy", "dataframe", "tensor"])
    @pytest.mark.parametrize("precision, dtype", [(32, torch.float32), ("float64", torch.float64)])
    def test_values_kept_at_the_requested_precision(self, make, precision, dtype):
        values = [[1, 2], [3, 4]]
        result = parse_tensor(make(values), "x", precision)
        assert result.dtype == dtype
        assert result.tolist() == values

    def test_list_of_filenames_is_kept_as_is(self):
        files = ["a.png", "b.png"]
        assert parse_tensor(files, "x", 32) is files

    @pytest.mark.parametrize("data", ["a.png", (1, 2), {"a": 1}, 3.0])
    def test_unsupported_type_raises_naming_the_input(self, data):
        with pytest.raises(TypeError, match="input_data must be"):
            parse_tensor(data, "input_data", 32)


class TestConvertPrecision:
    """Test convert_precision function."""

    def test_float32(self):
        """Test conversion to float32."""
        tensor = torch.tensor([1, 2, 3], dtype=torch.float64)
        result = convert_precision(tensor, "float32")
        assert result.dtype == torch.float32

    def test_float64(self):
        """Test conversion to float64."""
        tensor = torch.tensor([1, 2, 3], dtype=torch.float32)
        result = convert_precision(tensor, "float64")
        assert result.dtype == torch.float64

    def test_float16(self):
        """Test conversion to float16."""
        tensor = torch.tensor([1, 2, 3], dtype=torch.float32)
        result = convert_precision(tensor, "float16")
        assert result.dtype == torch.float16

    def test_int_precision(self):
        """Test integer precisions, as passed by ConceptDataset (default 32)."""
        tensor = torch.tensor([1, 2, 3], dtype=torch.float64)
        assert convert_precision(tensor, 32).dtype == torch.float32
        assert convert_precision(tensor, 16).dtype == torch.float16
        assert convert_precision(tensor.float(), 64).dtype == torch.float64

    def test_unsupported_precision_raises(self):
        """Test that unsupported precisions raise instead of passing through."""
        tensor = torch.tensor([1, 2, 3], dtype=torch.float32)
        for precision in ("unknown", "32", 8, None):
            with pytest.raises(ValueError, match="Unsupported precision"):
                convert_precision(tensor, precision)


class TestResolveSize:
    """Test resolve_size function."""

    def test_fractional_size(self):
        """Test fractional size conversion."""
        result = resolve_size(0.2, 100)
        assert result == 20

    def test_absolute_size(self):
        """Test absolute size passthrough."""
        result = resolve_size(50, 100)
        assert result == 50

    def test_zero_fraction(self):
        """Test zero fraction."""
        result = resolve_size(0.0, 100)
        assert result == 0

    def test_one_fraction(self):
        """Test full fraction."""
        result = resolve_size(1.0, 100)
        assert result == 100

    def test_invalid_fraction(self):
        """Test invalid fractional size raises error."""
        with pytest.raises(ValueError, match="Fractional size must be in"):
            resolve_size(1.5, 100)

        with pytest.raises(ValueError, match="Fractional size must be in"):
            resolve_size(-0.1, 100)

    def test_negative_absolute(self):
        """Test negative absolute size raises error."""
        with pytest.raises(ValueError, match="Absolute size must be non-negative"):
            resolve_size(-10, 100)

    def test_invalid_type(self):
        """Test invalid type raises error."""
        with pytest.raises(TypeError, match="Size must be int or float"):
            resolve_size("10", 100)

    @pytest.mark.parametrize("size, n, expected", [(0.29, 100, 29), (0.57, 100, 57), (0.58, 100, 58)])
    def test_exact_fraction_is_not_lost_to_float_error(self, size, n, expected):
        assert resolve_size(size, n) == expected


def _dataset(n, offset=0, labels=('size', 'flag'), types=('continuous', 'binary'),
             cardinalities=(1, 1), states=None, features=3, precision=32):
    """Rows numbered from ``offset``, so where each row ends up can be checked."""
    rows = torch.arange(offset, offset + n, dtype=torch.float32)
    concepts = torch.stack([rows] + [rows % 2] * (len(labels) - 1), dim=1)
    annotations = Annotations(labels=list(labels), types=list(types), states=states,
                              cardinalities=None if states else list(cardinalities))
    inputs = rows[:, None].repeat(1, features)
    return ConceptDataset(inputs, concepts, annotations=annotations, precision=precision)


class TestConcatDatasets:

    @pytest.mark.parametrize("count", [0, 1])
    def test_needs_two_datasets(self, count):
        with pytest.raises(ValueError, match="at least two"):
            concat_datasets(*[_dataset(3)] * count)

    @pytest.mark.parametrize("field, reference, other", [
        ("concept labels", {}, dict(labels=('size', 'other'))),
        ("cardinalities", {}, dict(types=('continuous', 'categorical'), cardinalities=(1, 3))),
        ("concept types", dict(types=('binary', 'binary')), dict(types=('binary', 'continuous'))),
        ("concept states", {}, dict(states=[['size'], ['on']])),  # same labels, other names
        ("input feature shape", {}, dict(features=4)),
        ("precision", {}, dict(precision=64)),
    ])
    def test_mismatch_raises_naming_the_field(self, field, reference, other):
        with pytest.raises(ValueError, match=f"agree on its {field};"):
            concat_datasets(_dataset(3, **reference), _dataset(3, **other))

    def test_embeddings_cannot_be_mixed_with_raw_inputs(self):
        reference, other = _dataset(3), _dataset(3)
        other.embs_precomputed = True
        with pytest.raises(ValueError, match="precomputed"):
            concat_datasets(reference, other)

    def test_generated_concepts_raise(self):
        reference, other = _dataset(3), _dataset(3)
        other.generated_concepts = {"annotator": other.concepts}
        with pytest.raises(ValueError, match="generated concepts"):
            concat_datasets(reference, other)

    def test_rows_are_stacked_in_order_and_inputs_left_untouched(self):
        """Concepts are matched by name: the continuous 'size' column was moved
        after 'flag' by reorder_by_type, and must not be moved again."""
        parts = [_dataset(4, 0), _dataset(2, 100), _dataset(3, 200)]
        merged = concat_datasets(*parts)

        expected = torch.cat([torch.arange(4), torch.arange(100, 102), torch.arange(200, 203)]).float()
        assert merged.n_samples == 9
        torch.testing.assert_close(merged.input_data[:, 0], expected)
        size = merged.concepts.tensor[:, merged.concept_names.index('size')]
        torch.testing.assert_close(size, expected)
        assert [p.n_samples for p in parts] == [4, 2, 3]
        torch.testing.assert_close(parts[0].concepts.tensor[:, parts[0].concept_names.index('size')],
                                   torch.arange(4).float())

    def test_has_its_own_cache_folder(self, tmp_path):
        """The merged rows are new data: their cache (e.g. embeddings) must not
        land in a part's folder, and the order of the parts matters."""
        a = ToyDataset("xor", n_gen=20, seed=0, root=str(tmp_path))
        b = ToyDataset("xor", n_gen=10, seed=1, root=str(tmp_path))
        ab, ba = concat_datasets(a, b), concat_datasets(b, a)
        folders = {a.processed_dir, b.processed_dir, ab.processed_dir, ba.processed_dir}
        assert len(folders) == 4
        assert ab.processed_dir == concat_datasets(a, b).processed_dir  # but stable


class TestColorize:
    """Test colorize function."""

    def test_red_channel(self):
        """Test colorization to red channel."""
        images = torch.ones(2, 28, 28)
        colors = torch.tensor([0, 0])  # Red
        result = colorize(images, colors)

        assert result.shape == (2, 3, 28, 28)
        assert torch.all(result[:, 0, :, :] == 1)  # Red channel
        assert torch.all(result[:, 1, :, :] == 0)  # Green channel
        assert torch.all(result[:, 2, :, :] == 0)  # Blue channel

    def test_green_channel(self):
        """Test colorization to green channel."""
        images = torch.ones(2, 28, 28)
        colors = torch.tensor([1, 1])  # Green
        result = colorize(images, colors)

        assert result.shape == (2, 3, 28, 28)
        assert torch.all(result[:, 1, :, :] == 1)  # Green channel
        assert torch.all(result[:, 0, :, :] == 0)  # Red channel
        assert torch.all(result[:, 2, :, :] == 0)  # Blue channel

    def test_blue_channel(self):
        """Test colorization to blue channel."""
        images = torch.ones(2, 28, 28)
        colors = torch.tensor([2, 2])  # Blue
        result = colorize(images, colors)

        assert result.shape == (2, 3, 28, 28)
        assert torch.all(result[:, 2, :, :] == 1)  # Blue channel
        assert torch.all(result[:, 0, :, :] == 0)  # Red channel
        assert torch.all(result[:, 1, :, :] == 0)  # Green channel

    def test_mixed_colors(self):
        """Test colorization with different colors."""
        images = torch.ones(3, 28, 28)
        colors = torch.tensor([0, 1, 2])  # Red, Green, Blue
        result = colorize(images, colors)

        assert result.shape == (3, 3, 28, 28)
        assert torch.all(result[0, 0, :, :] == 1)  # First image in red
        assert torch.all(result[1, 1, :, :] == 1)  # Second image in green
        assert torch.all(result[2, 2, :, :] == 1)  # Third image in blue

    def test_invalid_colors(self):
        """Test that invalid colors raise assertion error."""
        images = torch.ones(2, 28, 28)
        colors = torch.tensor([0, 3])  # 3 is invalid

        with pytest.raises((AssertionError, IndexError)):
            colorize(images, colors)

    def test_each_image_lands_in_its_own_channel_only(self):
        images = torch.randint(1, 256, (6, 5, 4), dtype=torch.uint8)  # non-square, no zeros
        colors = torch.tensor([2, 0, 1, 1, 2, 0])
        result = colorize(images, colors)
        assert result.dtype == torch.uint8
        for i, c in enumerate(colors.tolist()):
            assert torch.equal(result[i, c], images[i])
            assert result[i].sum() == images[i].sum()  # the other channels are black

    def test_negative_label_raises(self):
        with pytest.raises((AssertionError, IndexError, ValueError)):
            colorize(torch.ones(2, 4, 4), torch.tensor([-1, 0]))


if __name__ == '__main__':
    unittest.main()
