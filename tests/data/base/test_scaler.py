"""
Comprehensive tests for torch_concepts.data.base.scaler to increase coverage.
"""
import unittest
import warnings

import pytest
import torch
from torch_concepts.data.base.scaler import Scaler
from torch_concepts.data.scalers.standard import StandardScaler


class ConcreteScaler(Scaler):
    """Concrete implementation of Scaler for testing."""

    def fit(self, x, dim=0):
        """Fit by computing mean and std."""
        self.mean = x.mean(dim=dim, keepdim=True)
        self.std = x.std(dim=dim, keepdim=True)
        return self

    def transform(self, x):
        """Transform using mean and std."""
        return (x - self.mean) / (self.std + 1e-8)

    def inverse_transform(self, x):
        """Inverse transform."""
        return x * (self.std + 1e-8) + self.mean


class MinimalScaler(Scaler):
    """Minimal scaler that does nothing."""

    def fit(self, x, dim=0):
        return self

    def transform(self, x):
        return x

    def inverse_transform(self, x):
        return x


class TestScalerAbstractBase:
    """Tests for Scaler abstract base class."""

    def test_scaler_cannot_be_instantiated(self):
        """Test that Scaler abstract class cannot be instantiated directly."""
        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            scaler = Scaler()

    def test_concrete_scaler_can_be_instantiated(self):
        """Test that concrete implementation can be instantiated."""
        scaler = ConcreteScaler()
        assert isinstance(scaler, Scaler)

    def test_scaler_default_initialization(self):
        """Test Scaler initialization with default values."""
        scaler = ConcreteScaler()
        assert scaler.bias == 0.0
        assert scaler.scale == 1.0

    def test_scaler_custom_initialization(self):
        """Test Scaler initialization with custom values."""
        scaler = ConcreteScaler(bias=5.0, scale=2.0)
        assert scaler.bias == 5.0
        assert scaler.scale == 2.0

    def test_concrete_scaler_fit_method(self):
        """Test that fit method works correctly."""
        scaler = ConcreteScaler()
        data = torch.randn(100, 5)

        result = scaler.fit(data, dim=0)

        # fit should return self for chaining
        assert result is scaler
        assert hasattr(scaler, 'mean')
        assert hasattr(scaler, 'std')

    def test_concrete_scaler_transform_method(self):
        """Test that transform method works correctly."""
        scaler = ConcreteScaler()
        data = torch.randn(100, 5)

        scaler.fit(data, dim=0)
        transformed = scaler.transform(data)

        assert transformed.shape == data.shape
        # Transformed data should have mean ~0 and std ~1
        assert torch.allclose(transformed.mean(dim=0), torch.zeros(5), atol=1e-5)
        assert torch.allclose(transformed.std(dim=0), torch.ones(5), atol=1e-1)

    def test_concrete_scaler_inverse_transform_method(self):
        """Test that inverse_transform method works correctly."""
        scaler = ConcreteScaler()
        data = torch.randn(100, 5)

        scaler.fit(data, dim=0)
        transformed = scaler.transform(data)
        recovered = scaler.inverse_transform(transformed)

        # Should recover original data
        assert torch.allclose(recovered, data, atol=1e-5)

    def test_scaler_fit_transform_method(self):
        """Test that fit_transform method works correctly."""
        scaler = ConcreteScaler()
        data = torch.randn(100, 5)

        transformed = scaler.fit_transform(data, dim=0)

        assert transformed.shape == data.shape
        assert hasattr(scaler, 'mean')
        assert hasattr(scaler, 'std')
        # Should be same as calling fit then transform
        assert torch.allclose(transformed.mean(dim=0), torch.zeros(5), atol=1e-5)

    def test_scaler_fit_transform_different_dims(self):
        """Test fit_transform with different dim parameter."""
        scaler = ConcreteScaler()
        data = torch.randn(10, 20, 5)

        # Fit along dim=1
        transformed = scaler.fit_transform(data, dim=1)

        assert transformed.shape == data.shape
        assert scaler.mean.shape[1] == 1  # Reduced along dim=1

    def test_minimal_scaler_identity(self):
        """Test minimal scaler that does identity transformation."""
        scaler = MinimalScaler()
        data = torch.randn(50, 3)

        transformed = scaler.fit_transform(data)

        # Should be identity
        assert torch.allclose(transformed, data)

    def test_scaler_preserves_dtype(self):
        """Test that scaler preserves tensor dtype."""
        scaler = MinimalScaler()

        # Test with float32
        data_f32 = torch.randn(10, 5, dtype=torch.float32)
        result_f32 = scaler.fit_transform(data_f32)
        assert result_f32.dtype == torch.float32

        # Test with float64
        data_f64 = torch.randn(10, 5, dtype=torch.float64)
        result_f64 = scaler.fit_transform(data_f64)
        assert result_f64.dtype == torch.float64

    def test_scaler_with_1d_tensor(self):
        """Test scaler with 1D tensor."""
        scaler = ConcreteScaler()
        data = torch.randn(100)

        transformed = scaler.fit_transform(data, dim=0)

        assert transformed.shape == data.shape

    def test_scaler_with_3d_tensor(self):
        """Test scaler with 3D tensor."""
        scaler = ConcreteScaler()
        data = torch.randn(10, 20, 30)

        transformed = scaler.fit_transform(data, dim=0)

        assert transformed.shape == data.shape

    def test_scaler_method_chaining(self):
        """Test that fit returns self for method chaining."""
        scaler = ConcreteScaler()
        data = torch.randn(100, 5)

        # Should be able to chain fit().transform()
        result = scaler.fit(data).transform(data)

        assert result is not None
        assert result.shape == data.shape


class TestScalerEdgeCases:
    """Tests for edge cases in Scaler implementations."""

    def test_scaler_with_constant_data(self):
        """Test scaler with constant data (zero std)."""
        scaler = ConcreteScaler()
        data = torch.ones(100, 5) * 3.0  # All values are 3.0

        scaler.fit(data, dim=0)
        transformed = scaler.transform(data)

        # Should handle zero std gracefully (due to epsilon)
        assert not torch.isnan(transformed).any()
        assert not torch.isinf(transformed).any()

    def test_scaler_with_single_sample(self):
        """Test scaler with single sample."""
        scaler = MinimalScaler()
        data = torch.randn(1, 5)

        transformed = scaler.fit_transform(data, dim=0)

        assert transformed.shape == data.shape

    def test_scaler_with_empty_metadata(self):
        """Test that scaler works without using bias/scale attributes."""
        scaler = ConcreteScaler(bias=0.0, scale=1.0)
        data = torch.randn(50, 3)

        # Just verify it doesn't break with these attributes
        assert scaler.bias == 0.0
        assert scaler.scale == 1.0

        scaler.fit_transform(data)

    def test_scaler_roundtrip_consistency(self):
        """Test that transform -> inverse_transform is consistent."""
        scaler = ConcreteScaler()

        # Test multiple times with different data
        for _ in range(5):
            data = torch.randn(100, 10)
            scaler.fit(data, dim=0)

            transformed = scaler.transform(data)
            recovered = scaler.inverse_transform(transformed)

            assert torch.allclose(recovered, data, atol=1e-4)


class TestScalerSubclassRequirements:
    """Tests that verify subclass implementations."""

    def test_incomplete_scaler_raises_error(self):
        """Test that incomplete implementation raises TypeError."""

        class IncompleteScaler(Scaler):
            # Missing all abstract methods
            pass

        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            scaler = IncompleteScaler()

    def test_partial_scaler_raises_error(self):
        """Test that partially implemented scaler raises TypeError."""

        class PartialScaler(Scaler):
            def fit(self, x, dim=0):
                return self
            # Missing transform and inverse_transform

        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            scaler = PartialScaler()

    def test_all_methods_required(self):
        """Test that all abstract methods must be implemented."""

        # This should work - all methods implemented
        class CompleteScaler(Scaler):
            def fit(self, x, dim=0):
                return self

            def transform(self, x):
                return x

            def inverse_transform(self, x):
                return x

        scaler = CompleteScaler()
        assert isinstance(scaler, Scaler)


class TestZerosToOne:
    """Tests for zeros_to_one_ helper function."""

    def test_zeros_to_one_scalar_zero(self):
        """Test zeros_to_one_ with scalar zero value."""
        from torch_concepts.data.scalers.standard import zeros_to_one_

        # Test with scalar zero - should return 1.0
        result = zeros_to_one_(0.0)
        assert result == 1.0

    def test_zeros_to_one_scalar_nonzero(self):
        """Test zeros_to_one_ with scalar non-zero value."""
        from torch_concepts.data.scalers.standard import zeros_to_one_

        # Test with scalar non-zero - should return the value
        result = zeros_to_one_(2.5)
        assert result == 2.5

    def test_zeros_to_one_scalar_near_zero(self):
        """Test zeros_to_one_ with scalar near-zero value."""
        from torch_concepts.data.scalers.standard import zeros_to_one_

        # Test with scalar very small value - should return 1.0
        result = zeros_to_one_(1e-20)
        assert result == 1.0

    def test_zeros_to_one_tensor(self):
        """Test zeros_to_one_ with tensor input."""
        from torch_concepts.data.scalers.standard import zeros_to_one_

        scales = torch.tensor([1.0, 0.0, 2.5, 1e-20])
        result = zeros_to_one_(scales)

        # Zeros and near-zeros should be 1.0
        assert result[0] == 1.0
        assert result[1] == 1.0
        assert result[2] == 2.5
        assert result[3] == 1.0


class TestStandardScalerExtended:
    """Extended tests for StandardScaler."""

    def test_standard_scaler_fit_transform(self):
        """Test StandardScaler fit and transform."""
        from torch_concepts.data.scalers.standard import StandardScaler

        scaler = StandardScaler()
        data = torch.randn(100, 5) * 10 + 5

        # Fit the scaler
        scaler.fit(data)

        # Transform the data
        transformed = scaler.transform(data)

        # Check that mean is close to 0 and std is close to 1
        assert torch.allclose(transformed.mean(dim=0), torch.zeros(5), atol=0.1)
        assert torch.allclose(transformed.std(dim=0), torch.ones(5), atol=0.1)

    def test_standard_scaler_inverse_transform(self):
        """Test StandardScaler inverse transform."""
        from torch_concepts.data.scalers.standard import StandardScaler

        scaler = StandardScaler()
        data = torch.randn(100, 5) * 10 + 5

        scaler.fit(data)
        transformed = scaler.transform(data)
        reconstructed = scaler.inverse_transform(transformed)

        assert torch.allclose(data, reconstructed, atol=0.01)

    def test_standard_scaler_1d_data(self):
        """Test StandardScaler with 1D data."""
        from torch_concepts.data.scalers.standard import StandardScaler

        scaler = StandardScaler()
        data = torch.randn(100) * 10 + 5

        scaler.fit(data)
        transformed = scaler.transform(data)

        assert transformed.shape == data.shape

    def test_standard_scaler_constant_feature(self):
        """Test StandardScaler with constant feature (zero variance)."""
        from torch_concepts.data.scalers.standard import StandardScaler

        scaler = StandardScaler()
        # Create data with one constant feature
        data = torch.randn(100, 3)
        data[:, 1] = 5.0  # Constant feature

        scaler.fit(data)
        transformed = scaler.transform(data)

        # Constant feature should remain constant (std = 1 from zeros_to_one_)
        assert torch.allclose(transformed[:, 1], torch.zeros(100), atol=0.01)

    def test_standard_scaler_fit_transform_chaining(self):
        """Test StandardScaler fit_transform method chaining."""
        from torch_concepts.data.scalers.standard import StandardScaler

        scaler = StandardScaler()
        data = torch.randn(100, 5) * 10 + 5

        # fit() should return self for chaining
        result = scaler.fit(data)
        assert result is scaler

        # Now we can transform
        transformed = scaler.transform(data)
        assert transformed.shape == data.shape

    def test_standard_scaler_different_axis(self):
        """Test StandardScaler with different axis parameter."""
        from torch_concepts.data.scalers.standard import StandardScaler

        scaler = StandardScaler(axis=1)
        data = torch.randn(10, 100)

        scaler.fit(data)
        transformed = scaler.transform(data)

        # Should normalize along axis 1
        assert transformed.shape == data.shape


@pytest.mark.parametrize("axis", [0, 1, -1, (0, 1)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_standard_scaler_fit_transform_uses_configured_axis(
    axis: int | tuple[int, ...], dtype: torch.dtype,
) -> None:
    """Combined fitting preserves axis, dtype, statistics, and inverse behavior."""
    data: torch.Tensor = torch.arange(end=24, dtype=dtype).reshape((2, 3, 4))
    scaler: StandardScaler = StandardScaler(axis=axis)
    reference: StandardScaler = StandardScaler(axis=axis).fit(x=data)

    transformed: torch.Tensor = scaler.fit_transform(x=data)

    torch.testing.assert_close(actual=transformed, expected=reference.transform(x=data))
    torch.testing.assert_close(actual=scaler.mean, expected=reference.mean)
    torch.testing.assert_close(actual=scaler.std, expected=reference.std)
    torch.testing.assert_close(actual=scaler.inverse_transform(x=transformed), expected=data)
    assert transformed.dtype == dtype
    assert transformed.shape == data.shape


@pytest.mark.parametrize("dim", [0, 1, -1])
def test_standard_scaler_explicit_dim_preserves_configured_axis(dim: int) -> None:
    """An explicit dimension applies only to the current fit operation."""
    data: torch.Tensor = torch.tensor([[1., 2., 3.], [4., 6., 8.]])
    scaler: StandardScaler = StandardScaler(axis=1)
    reference: StandardScaler = StandardScaler(axis=dim).fit(x=data)

    transformed: torch.Tensor = scaler.fit_transform(x=data, dim=dim)

    torch.testing.assert_close(actual=transformed, expected=reference.transform(x=data))
    scaler.fit(x=data, dim=dim)
    torch.testing.assert_close(actual=scaler.mean, expected=reference.mean)
    torch.testing.assert_close(actual=scaler.std, expected=reference.std)
    assert scaler.axis == 1

    scaler.fit(x=data)
    torch.testing.assert_close(actual=scaler.mean, expected=data.mean(dim=1, keepdim=True))


def test_standard_scaler_fit_transform_invalid_dim_preserves_statistics() -> None:
    """An invalid dimension raises before changing fitted statistics."""
    data: torch.Tensor = torch.tensor([[1., 2.], [3., 4.]])
    scaler: StandardScaler = StandardScaler().fit(x=data)
    original_mean: torch.Tensor = scaler.mean.clone()
    original_std: torch.Tensor = scaler.std.clone()

    with pytest.raises(IndexError):
        scaler.fit_transform(x=data, dim=data.ndim)

    torch.testing.assert_close(actual=scaler.mean, expected=original_mean)
    torch.testing.assert_close(actual=scaler.std, expected=original_std)


class TestStandardScalerEdgeCases:
    """Statistics, degenerate columns and device moves."""

    def test_transform_uses_the_fitted_statistics(self):
        """Data other than the fitting (train) data is mapped with the train
        statistics, not standardised again: a shift of 2 stds stays visible."""
        train = torch.randn(1000, 3) * 2 + 5
        scaler = StandardScaler().fit(train)
        assert (scaler.transform(train + 4).mean(0) > 1.5).all()

    @pytest.mark.parametrize("value", [0.1, -3.3, 1234.567, 12345.678])
    def test_constant_column_does_not_amplify_deviations(self, value):
        """A column constant in training has zero variance up to rounding, so it
        gets unit scale: a later deviation of 1 stays about 1 instead of being
        divided by the rounding error of its std. (One (n, 1) column, the layout
        ScalerModule fits each continuous concept on.)"""
        x = torch.full((1001, 1), value)  # 1000 rows round exactly on arm64, not on x86
        scaler = StandardScaler().fit(x)
        assert (scaler.transform(x + 1) - 1).abs().max() < 0.1

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_non_finite_value_stays_in_its_column(self, bad):
        x = torch.randn(50, 3)
        reference = StandardScaler().fit_transform(x)
        x[7, 1] = bad
        out = StandardScaler().fit_transform(x)
        torch.testing.assert_close(out[:, [0, 2]], reference[:, [0, 2]])

    def test_single_row_fit_is_finite(self):
        x = torch.tensor([[1.0, 2.0, 3.0]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # torch warns about the degrees of freedom
            out = StandardScaler().fit_transform(x)
        assert torch.isfinite(out).all()

    def test_to_moves_the_statistics_and_lightning_uses_it(self):
        """``to`` moves mean/std in place, which lets Lightning move a scaler
        shipped inside a batch along with the tensors (meta: no GPU needed)."""
        from lightning_fabric.utilities.apply_func import move_data_to_device

        scaler = StandardScaler().fit(torch.randn(10, 3))
        assert scaler.to('cpu') is scaler
        batch = {"x": torch.zeros(2, 3), "scalers": {"input": scaler}}
        moved = move_data_to_device(batch, torch.device("meta"))
        assert moved["scalers"]["input"].mean.device.type == "meta"
        assert moved["scalers"]["input"].std.device.type == "meta"
        assert scaler.transform(moved["x"]).device.type == "meta"


if __name__ == '__main__':
    unittest.main()
