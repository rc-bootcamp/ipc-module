#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Copyright (c) 2025, Katsuma Inoue. All rights reserved.
# This code is licensed under the MIT License.

__all__ = ["UnivariateViewer", "UnivariateProfiler"]

import functools
import os

import joblib
import numpy as np
import polars as pl
import polars.selectors as cs

from . import config, polynomial
from .helper import (
    _as_float_array,
    _iter_ipc_candidates,
    _validate_surrogate_num,
    get_backend_name,
    import_backend,
    make_delay_list,
    make_permutation,
    truncate_tuple,
    zeros_like,
)
from .regressor import BatchRegressor
from .tqdm import tqdm


class UnivariateViewer(object):
    """
    Viewer class to load and visualize profiling results.
    This class does not have the original time series (i.e., `us` and `xs`), so it cannot calculate IPC.
    """

    def __init__(self, path: str | os.PathLike[str] | None, method: int | tuple | None = None):
        """
        Parameters:
            path (str): File path to load results.
            method (int | tuple | None, optional): Filter method (see `filter_by` method).

        Notes:
            You can partially load results by specifying the `method` argument.

        Examples:
            ```python
            viewer = UnivariateViewer("path/to/results.npz")  # Load all results
            viewer = UnivariateViewer("path/to/results.npz", method=3)  # Load only degree sums of 3
            viewer = UnivariateViewer("path/to/results.npz", method=(2, 1))  # Load only degree tuple of (2, 1)
            ```
        """
        self.backend = np
        if path is None:
            self.results = {}
            self.rank = np.array(0)
            self.info = {}
        else:
            self.load(path, method=method)

    def __getitem__(self, degree_tuple: tuple):
        """
        Retrieves profiling results for a given degree tuple.

        Parameters:
            degree_tuple (tuple): Degree tuple to fetch results for (e.g., (1, 2), (3,), etc.).

        Returns:
            delay (list): Evaluated delays (e.g., [(0,), (1,), ...]), with length matching the number of delays.
            ipc_base (np.ndarray): IPCs for original data, shaped as [# of delays, *batch_shape, 1].
            ipc_surr (np.ndarray): IPCs for surrogate data, shaped as [# of surrogates, *batch_shape, 1].

        Examples:
            ```python
            delay, ipc_base, ipc_surr = viewer[(2, 1)]  # Fetch results for degree tuple (2, 1)
            ```
        """
        assert type(degree_tuple) is tuple
        if degree_tuple not in self.results:
            return None
        delay, base, surr = self.results[degree_tuple]
        return delay, self.to_numpy(base), self.to_numpy(surr)

    def __len__(self):
        return len(self.results)

    @property
    def backend_name(self):
        return self.backend.__name__

    @staticmethod
    def filter_by(method: int | tuple | None = None):
        """
        Creates a filter function based on the specified method.

        Parameters:
            method (int | tuple | None, optional): Method to filter by. Either an integer, a tuple of degrees, or None.

        Returns:
            filter_func (callable | None): A function that takes a degree tuple as input and returns True if it matches the filter criteria, or None if no filtering is applied.

        Notes:
            You might not directly use this method; a function with `method` argument in other methods calls this internally.
            The filter function works as follows based on the `method` type:

            |Type of `method`|Description|
            |-|-|
            | `int` (positive) | Extract degree tuples where the sum of degrees equals the specified value (e.g., `3` extracts with degree sums of 3, such as `(1, 2)` and `(3,)`). |
            | `int` (negative) | Extract degree tuples where the length of degree tuple equals the specified value (e.g., `-3` extracts with degree lengths of 3, such as `(1, 1, 1)` and `(2, 2, 3)`). |
            | `tuple` | Extract only degree tuples that match the specified tuple of degrees. |
            | `None` | No filtering, i.e., extract all degree tuples (default). |
        """
        if type(method) is int:
            if method > 0:
                return lambda key: sum(key) == method
            elif method < 0:
                return lambda key: len(key) == -method
            else:
                raise ValueError("filter method should be non-zero value.")
        elif type(method) is tuple:
            return lambda key: key == method
        else:
            return method

    @staticmethod
    def to_numpy(val):
        name = val.__class__.__module__
        if name == "torch":
            return val.detach().cpu().numpy()
        elif name == "cupy":
            return import_backend(val).asnumpy(val)
        else:
            return val

    def to_backend(self, val: np.ndarray):
        name = self.backend_name
        if name == "torch":
            return self.backend.from_numpy(val).to(self.us.device)
        elif name == "cupy":
            with self.us.device:
                return self.backend.asarray(val)
        else:
            return val

    def keys(self, method: int | tuple | None = None):
        if method is None:
            return self.results.keys()
        else:
            return filter(self.filter_by(method), self.results.keys())

    def items(self, method: int | tuple | None = None):
        return map(lambda key: (key, self[key]), self.keys(method))

    def values(self, method: int | tuple | None = None):
        return map(lambda key: self[key], self.keys(method))

    def calc_surr_max(self, key=None, surr=None, max_scale=1.0):
        if surr is None:
            surr = self.results[key][2]
        surr = self.to_numpy(surr)
        if surr.shape[0] == 0:
            return np.zeros(surr.shape[1:], dtype=surr.dtype)
        return np.max(surr, axis=0) * max_scale

    def _filter_ipc(self, base, surr, max_scale):
        if surr.shape[0] == 0:
            return base
        return np.where(base > self.calc_surr_max(surr=surr, max_scale=max_scale), base, 0)

    @staticmethod
    def _select_batch(values, extracted_batch):
        # Move the sample axis out of the way before indexing the batch axes.
        values = np.moveaxis(values[..., 0], 0, -1)
        return np.moveaxis(values[(*extracted_batch, slice(None))], -1, 0)

    def to_dataframe(
        self,
        method: int | tuple | None = None,
        extracted_batch: tuple = (...,),
        squeeze: bool = False,
        truncate_by_rank: bool = True,
        leave: bool = False,
        max_scale: float = 1.0,
    ):
        """
        Converts the profiling results to a polars DataFrame for easier analysis and visualization.

        Parameters:
            method (int | tuple | None, optional): Filter method (see `filter_by` method).
            extracted_batch (tuple, optional): Batch indices to extract from the results.
            squeeze (bool, optional): Whether to squeeze singleton dimensions in the IPCs.
            truncate_by_rank (bool, optional): Whether to truncate IPCs by rank.
            leave (bool, optional): Whether to leave the progress bar after completion.
            max_scale (float, optional): Surrogate max scaling factor for IPC thresholding.

        Returns:
            df (pl.DataFrame): `polars.DataFrame` containing the profiling results.
            rank (np.ndarray): Rank array. The shape is equal to the batch shape.

        Examples:
            ```python
            df, rank = viewer.to_dataframe(method=3, squeeze=True)  # Convert results with degree sums of 3 to DataFrame
            df, rank = viewer.to_dataframe(method=(2, 1), truncate_by_rank=False)  # Convert results for degree tuple (2, 1) without truncation
            df, rank = viewer.to_dataframe(max_scale=2.0)  # Convert all results with surrogate max scaled by 2.0
            ```
        """
        keys = list(self.keys(method))
        rank = self.rank[extracted_batch]
        max_length = max(map(len, keys), default=0)
        degrees, components, delays, ipcs = [], [], [], []
        for degree_tuple in tqdm(keys, leave=leave, disable=not config.SHOW_PROGRESS_BAR):
            delay, base, surr = self[degree_tuple]
            degrees.append(np.full(len(delay), sum(degree_tuple), dtype=np.int32))
            c_mat = np.full((len(delay), max_length), -1, dtype=np.int32)
            c_mat[:, : len(degree_tuple)] = degree_tuple
            components.append(c_mat)
            d_mat = np.full((len(delay), max_length), -1, dtype=np.int32)
            d_mat[:, : len(degree_tuple)] = delay
            delays.append(d_mat)
            base = self._select_batch(base, extracted_batch)
            surr = self._select_batch(surr, extracted_batch)
            ipcs.append(self._filter_ipc(base, surr, max_scale))
        if max_length == 0:
            degrees = np.empty((0,), dtype=np.int32)
            components = np.empty((0,), dtype=np.int32)
            delays = np.empty((0,), dtype=np.int32)
            ipcs = np.empty((0, *rank.shape), dtype=np.float64)
        else:
            degrees = np.concatenate(degrees, axis=0)
            components = np.concatenate(components, axis=0)
            delays = np.concatenate(delays, axis=0)
            ipcs = np.concatenate(ipcs, axis=0)
        if squeeze:
            axes = tuple(axis for axis, size in enumerate(rank.shape) if size == 1)
            ipcs = ipcs.squeeze(axis=tuple(axis + 1 for axis in axes))
            rank = rank.squeeze(axis=axes)
        df = pl.DataFrame(
            {
                "degree": np.array(degrees),
                **{f"cmp_{idx}": components[:, idx] for idx in range(max_length)},
                **{f"del_{idx}": delays[:, idx] for idx in range(max_length)},
                **{
                    f"ipc_{'_'.join(map(str, idx))}": ipcs[(slice(None), *idx)]
                    for idx in np.ndindex(*ipcs.shape[1:])
                },
            }
        )
        if truncate_by_rank:
            rounding = 8 * np.finfo(ipcs.dtype).eps if ipcs.dtype.kind == "f" else 0
            for idx in np.ndindex(*ipcs.shape[1:]):
                col = f"ipc_{'_'.join(map(str, idx))}"
                limit = float(rank[idx])
                # Do not drop a component just because the sum rounded above the rank.
                limit += rounding * limit
                df = df.sort(pl.col(col), descending=True)
                df = df.with_columns(pl.col(col).cast(pl.Float64).cum_sum().name.prefix("acc_"))
                df = df.with_columns(
                    pl.when(pl.col(f"acc_{col}") > limit)
                    .then(0.0)
                    .otherwise(pl.col(col))
                    .alias(col)
                )
            df = df.select(~cs.starts_with("acc_")).sort(pl.col("degree"))
        return df, rank

    def total(self, method: int | tuple | None = None, max_scale: float = 1.0):
        """
        Calculates the total IPCs over all degree tuples stored in the results,
        optionally filtered by a specified method.

        Parameters:
            method (int | tuple | None, optional): Filter method (see `filter_by` method).
            max_scale (float, optional): Surrogate max scaling factor for IPC thresholding.

        Returns:
            total_ipc (np.ndarray | None): Total IPCs over all degree tuples. The shape is equal to the batch shape.

        Examples:
            ```python
            ipc_all = viewer.total()  # Calculate total IPCs for all degree tuples
            ipc_3 = viewer.total(method=3)  # Calculate total IPCs for degree sums of 3
            ipc_2_1 = viewer.total(method=(2, 1))  # Calculate total IPCs for degree tuple (2, 1)
            ```
        """
        ipcs = [
            self._filter_ipc(base, surr, max_scale) for _, (_, base, surr) in self.items(method)
        ]
        if ipcs:
            return np.concatenate(ipcs, axis=0).sum(axis=0)[..., 0]

    def save(self, path: str | os.PathLike[str], **kwargs):
        """
        Saves the profiling results to a specified file path in either `.npz` or joblib format.

        Parameters:
            path (str): File path to save the results.
            kwargs (dict): Additional information to save alongside the results.

        Notes:
            If the extension is `.npz`, the results are saved in compressed format using [`numpy.savez_compressed`](https://numpy.org/doc/stable/reference/generated/numpy.savez_compressed.html).
            Otherwise, they are saved using [`joblib.dump`](https://joblib.readthedocs.io/en/latest/generated/joblib.dump.html).

            NPZ metadata must be representable as NumPy arrays without object dtype.
            Only load joblib files from trusted sources.
        """
        path = os.fspath(path)
        is_npz = path.endswith(".npz")
        if is_npz:
            metadata = {}
            for key, value in kwargs.items():
                arr = np.asarray(value)
                if arr.dtype.hasobject:
                    raise ValueError(f"NPZ metadata {key!r} cannot contain Python objects")
                metadata[f"kwargs/{key}"] = arr
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if is_npz:
            with open(path, mode="wb") as f:
                np.savez_compressed(
                    f,
                    **{
                        "_".join(map(str, degree_tuple)) + f"/{key}": np.asarray(val)
                        for degree_tuple, (delay, base, surr) in self.items()
                        for key, val in dict(delay=delay, base=base, surr=surr).items()
                    },
                    **metadata,
                    rank=self.rank,
                )
        else:
            with open(path, mode="wb") as f:
                joblib.dump(
                    [{key: value for key, value in self.items()}, self.rank, kwargs],
                    f,
                    compress=True,
                )

    def load(self, path: str | os.PathLike[str], method: int | tuple | None = None):
        """Load results, optionally selecting degrees. Only load trusted joblib files."""
        path = os.fspath(path)
        predicate = self.filter_by(method)
        if path.endswith(".npz"):
            with np.load(path, allow_pickle=False) as npz:
                degrees = {
                    tuple(map(int, key.split("/", 1)[0].split("_")))
                    for key in npz.files
                    if key.endswith("/base") and not key.startswith("kwargs/")
                }
                results = {}
                for degree in sorted(degrees, key=lambda value: (sum(value), *value)):
                    if predicate is not None and not predicate(degree):
                        continue
                    prefix = "_".join(map(str, degree))
                    results[degree] = tuple(
                        npz[f"{prefix}/{name}"] for name in ("delay", "base", "surr")
                    )
                rank = npz["rank"]
                info = {
                    key.removeprefix("kwargs/"): npz[key]
                    for key in npz.files
                    if key.startswith("kwargs/")
                }
        else:
            with open(path, mode="rb") as f:
                results, rank, *rest = joblib.load(f)
            if predicate is not None:
                results = {key: value for key, value in results.items() if predicate(key)}
            info = rest[0] if rest else {}
        self._set_rank(rank)
        self.results, self.info = results, info

    def _set_rank(self, rank):
        self.rank = rank


class UnivariateProfiler(UnivariateViewer):
    """
    Profiler class to calculate the IPCs for univariate input time series.

    Notes:
        This class inherits from `UnivariateViewer`, enabling it to load and convert profiling results into a DataFrame.
        It stores `us` and `xs`, allowing IPC calculations via the `calc` method.
        However, it does not support saving or loading time series data directly, as they can be large.
    """

    def __init__(
        self,
        us,
        xs,
        poly_name: str = "GramSchmidt",
        poly_param: dict | None = None,
        surrogate_num: int = 1000,
        surrogate_seed: int = 0,
        axis1: int = 0,
        axis2: int = -1,
        **regressor_kws,
    ):
        """
        Parameters:
            us (Any): Input time series. Must be at least 2D and univariate (shape: [t, ..., 1]).
            xs (Any): Output time series. Must be at least 2D (shape: [t, ..., N]).
            poly_name (str, optional): Polynomial class name to use, selectable from the `polynomial` module.
            poly_param (dict | None, optional): Parameters for the polynomial class.
            surrogate_num (int, optional): Number of surrogate datasets to generate. Zero disables surrogate thresholding.
            surrogate_seed (int, optional): Random seed for generating surrogate data.
            axis1 (int, optional): Axis for time steps; `us` and `xs` must match along this axis.
            axis2 (int, optional): Axis for variables; defaults to -1 (last axis) for both `us` and `xs`.
            regressor_kws (dict): Additional arguments for the `BatchRegressor` class.

        Notes:
            Currently supported backends are NumPy, CuPy, and PyTorch.
            The following conditions must be met for `us` and `xs`:

            - Both must use the same backend.
            - Both must be at least 2D arrays.
            - `axis1` and `axis2` must be different.
            - They must have the same size along `axis1` (time steps).
            - `us` must be univariate along `axis2` (i.e., size 1).

            `GramSchmidt` is recommended as the default polynomial class.
            If you know the specific distribution of `us`, other polynomial classes may perform better.
            See the table below for the correspondence between distributions and polynomial classes
            (Reference: [D. Xiu et al. 2002](https://epubs.siam.org/doi/10.1137/S1064827501387826)):

            | Distribution of `us` | Polynomial | Support |
            |-|-|-|
            | Normal (Gaussian) | `Hermite` | (-∞, ∞) |
            | Gamma | `Laguerre` | [0, ∞) |
            | Beta | `Jacobi` | [0, 1] |
            | Uniform | `Legendre` | [-1, 1] |
            | Binomial | `Krawtchouk` | {0, 1, ..., n} |

            `BatchRegressor` is used internally to compute IPCs in batches, allowing efficient processing of large datasets.
            The keyword arguments for `BatchRegressor` can be passed via `**regressor_kws`.

            | Option | Description | Default |
            |-|-|-|
            | `offset` | The offset applied to the time series data. | `1000` |
            | `debias` | If `True`, removes the mean from the data. | `True` |
            | `normalize` | If `True`, scales the data to unit variance. | `False` |
            | `threshold_mode` | Determines the singular value thresholding mode, either 'linear' or 'sqrt'. | `'linear'` |
        """
        backend_name = get_backend_name(us)
        if backend_name not in ("numpy", "cupy", "torch") or backend_name != get_backend_name(xs):
            raise TypeError("us and xs must use the same NumPy, CuPy, or PyTorch backend")
        if us.ndim < 2 or xs.ndim < 2:
            raise ValueError("us and xs must both have time and variable axes")
        if backend_name in ("cupy", "torch") and us.device != xs.device:
            raise ValueError("us and xs must be on the same device")
        _validate_surrogate_num(surrogate_num)
        poly_class = getattr(polynomial, poly_name, None)
        if (
            not isinstance(poly_class, type)
            or not issubclass(poly_class, polynomial.BasePolynomial)
            or poly_class is polynomial.BasePolynomial
        ):
            raise ValueError(f"unknown polynomial class: {poly_name!r}")
        self.axis1, self.axis2 = axis1, axis2
        self.backend = import_backend(us)
        self.us = _as_float_array(self.backend.moveaxis(us, [axis1, axis2], [-2, -1]))
        xs = self.backend.moveaxis(xs, [axis1, axis2], [-2, -1])
        if self.us.shape[-2] != xs.shape[-2]:
            raise ValueError("us and xs must have the same number of time steps")
        if self.us.shape[-1] != 1:
            raise ValueError("us must be univariate")
        self.batch_shape = np.broadcast_shapes(self.us.shape[:-2], xs.shape[:-2])
        if poly_param is None:
            poly_param = {}
        self.poly_cls = functools.partial(poly_class, axis=-2, **poly_param)
        self.poly = self.poly_cls(self.us)
        self.regressor = BatchRegressor(xs, **regressor_kws)
        length = self.us.shape[-2]
        rnd = np.random.default_rng(surrogate_seed)
        pbar = tqdm(
            rnd.spawn(surrogate_num), total=surrogate_num, disable=not config.SHOW_PROGRESS_BAR
        )
        pbar.set_description("random_seq")
        self.perms = np.zeros((surrogate_num, length), dtype=np.int32)
        for idx, rnd in enumerate(pbar):
            self.perms[idx] = make_permutation(length, rnd=rnd, tolist=False)
        self.perms = self.to_backend(self.perms)
        self.results = dict()

    @property
    def rank(self):
        if hasattr(self, "_loaded_rank"):
            return self._loaded_rank
        return np.broadcast_to(self.to_numpy(self.regressor.rank), self.batch_shape)

    def _set_rank(self, rank):
        self._loaded_rank = rank

    def calc(
        self,
        degree_sum: int | tuple[int, ...] | list[int | tuple[int, ...]] = 1,
        delay_max: int | list[int] = 100,
        zero_offset: bool | int = True,
        method: int | tuple | None = None,
    ):
        """
        Calculate the IPCs for the given degree sums and delay ranges.

        Parameters:
            degree_sum (int | tuple | list, optional): Degree sums to compute.
            delay_max (int | list, optional): Delay ranges for the degree sums.
            zero_offset (bool | int, optional): Include zero delay or specify an offset.
            method (int | tuple | None, optional): Filter method (refer to `filter_by` method).

        Notes:
            A top-level list or tuple combines degree sums. Use a nested tuple (e.g. `[(2, 1)]`)
            to select a specific set of degrees. An integer `delay_max` applies to every entry;
            a list must have one value per entry. The largest evaluated delay cannot exceed `offset`.
            Calculating after `load` replaces the loaded data rather than mixing results from different series.

        Examples:
            ```python
            profiler.calc(1, 5)  # (1,) with delays 0 to 4.
            profiler.calc(2, 6, zero_offset=False)  # (1, 1), (2,) with delays 1 to 6.
            profiler.calc(2, 6, zero_offset=2) # (1, 1), (2,) with delays 2 to 7.
            profiler.calc([2, 3], [7, 8])  # (1, 1), (2,) with delays 0 to 6; (1, 1, 1), (2, 1), (3,) with delays 0 to 7.
            profiler.calc(4, 9, method=lambda key: max(key) >= 2)  # (4,), (3, 1), (2, 2), (2, 1, 1) with delays 0 to 8.
            profiler.calc(5, 10, method=-2)  # (4, 1), (3, 2) with delays 0 to 9.
            ```
        """
        predicate = self.filter_by(method)
        candidates = [
            candidate
            for candidate in _iter_ipc_candidates(degree_sum, delay_max, zero_offset)
            if predicate is None or predicate(candidate[0])
        ]
        offset = self.regressor.offset
        for _, delay_range, _ in candidates:
            if delay_range[-1] > offset:
                raise ValueError(f"maximum delay {delay_range[-1]} exceeds offset {offset}")
        if candidates and hasattr(self, "_loaded_rank"):
            del self._loaded_rank
            self.results.clear()
            self.info = {}

        total = sum(length + len(self.perms) for _, _, length in candidates)
        with tqdm(total=total, disable=not config.SHOW_PROGRESS_BAR) as pbar:
            for degree_tuple, delay_range, _ in candidates:
                pbar.set_description(truncate_tuple(degree_tuple))
                delay_list = make_delay_list(delay_range, degree_tuple)
                remaining = iter(delay_list)
                out = self.regressor(self.poly, degree_tuple, next(remaining))
                ipc_base = zeros_like(out, (len(delay_list), *out.shape))
                ipc_base[0] = out
                pbar.update(1)
                for idx, delays in enumerate(remaining, start=1):
                    ipc_base[idx] = self.regressor(self.poly, degree_tuple, delays)
                    pbar.update(1)

                ipc_surr = zeros_like(out, (len(self.perms), *out.shape))
                # Keep the original surrogate delays when they fit in the available history.
                start = int(len(degree_tuple) <= offset)
                delays = tuple(range(start, start + len(degree_tuple)))
                for idx, perm in enumerate(self.perms):
                    ipc_surr[idx] = self.regressor(
                        self.poly, degree_tuple, delays, formatter=(..., perm, slice(None))
                    )
                    pbar.update(1)
                self.results[degree_tuple] = (delay_list, ipc_base, ipc_surr)
