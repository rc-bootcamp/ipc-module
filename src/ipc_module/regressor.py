#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Copyright (c) 2025, Katsuma Inoue. All rights reserved.
# This code is licensed under the MIT License.

__all__ = ["BatchRegressor"]

import functools
import math
import operator

from .helper import _as_float_array, _center, _is_int, backend_max, backend_std, import_backend
from .polynomial import BasePolynomial


class BatchRegressor(object):
    """
    BatchRegressor performs singular value decomposition (SVD) on the provided time series data `xs`
    and uses the resulting left singular vectors to compute the regression of polynomial features.
    """

    def __init__(self, xs, offset=1000, debias=True, normalize=False, threshold_mode="linear"):
        """
        Parameters:
            xs (ndarray): Time series data with shape [*batch_shape, T, D].
            offset (int, optional): Offset applied to the time series data.
            debias (bool, optional): Removes the mean from the data if set to True.
            normalize (bool, optional): Scales the data to unit variance if set to True.
            threshold_mode (str, optional): Determines the singular value thresholding mode, either 'linear' or 'sqrt'.

        Notes:
            `BatchRegressor` is used inside `UnivariateProfiler` and is not intended to be used directly by users.
            The behavior of the regressor can be specified when you create an instance of `UnivariateProfiler`.

        """
        self.backend = import_backend(xs)
        if xs.ndim < 2 or xs.shape[-1] == 0:
            raise ValueError("xs must have time and non-empty variable axes")
        self.length = xs.shape[-2]
        if not _is_int(offset) or not 0 <= offset < self.length:
            raise ValueError(f"offset must be an integer in [0, {self.length})")
        if threshold_mode not in ("linear", "sqrt"):
            raise ValueError("threshold_mode must be 'linear' or 'sqrt'")
        self.offset = int(offset)
        samples = _as_float_array(xs[..., self.offset :, :])
        if debias:
            samples = _center(samples, axis=-2)
        if normalize:
            std = backend_std(samples, axis=-2, keepdims=True)
            std[std < self.backend.finfo(std.dtype).eps] = 1.0
            samples = samples / std
        self.left, self.sigma, _right = self.backend.linalg.svd(samples, full_matrices=False)
        # Compare singular values and tolerance in the same units.
        m, n = samples.shape[-2:]
        factor = max(m, n) if threshold_mode == "linear" else 0.5 * math.sqrt(m + n + 1)
        sigma_max = backend_max(self.sigma, axis=-1, keepdims=True)
        self.eps = sigma_max * (self.backend.finfo(self.sigma.dtype).eps * factor)
        self.mask = (self.sigma > self.eps)[..., None]  # [*bs, min(T, D), 1]

    @property
    def rank(self):
        return self.mask.sum(axis=(-2, -1))

    def calc(self, y):
        if self.backend.__name__ == "torch":
            y = y.to(dtype=self.left.dtype)
        else:
            y = _as_float_array(y)
        dot = self.backend.matmul(
            self.left.swapaxes(-2, -1), y
        )  # [*bs, T, D], [*bs, T, Y] -> [*bs, D, Y]
        dot = ((dot * dot) * self.mask).sum(axis=-2)  # [*bs, D, Y], [*bs, D, 1] -> [*bs, Y]
        var = (y * y).sum(axis=-2)  # [*bs, T, Y] -> [*bs, Y]
        return dot / (var + (var == 0))

    def __call__(self, poly: BasePolynomial, degrees: tuple[int], delays: tuple[int], formatter=()):
        target = functools.reduce(
            operator.mul,
            [
                poly[(deg, *formatter)][..., self.offset - gap : self.length - gap, :]
                for deg, gap in zip(degrees, delays, strict=True)
            ],
            1,
        )
        return self.calc(target)
