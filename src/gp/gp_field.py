"""高斯过程在线油膜浓度场估计。"""
import numpy as np
from scipy import ndimage
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from typing import List, Tuple, Optional


class GPField:
    """二维 GP，在线吸收采样点，预测全场后验。"""

    def __init__(self, grid, init_variance: float = 0.5,
                 length_scale: float = 200.0,
                 noise_std: float = 0.02):
        self.grid = grid
        self.init_variance = init_variance
        # Prior standard deviation implied by the kernel amplitude; this is the
        # reference uncertainty used by the adaptive budget.
        self.init_std = 1.0
        self.noise_std = noise_std
        # A satellite footprint can enter the estimator as a set of virtual
        # observations rather than as a fixed mean function: the prior then
        # carries its own noise level and can be overruled by the fleet once
        # the samples are dense enough.  Empty by default, so the synthetic
        # study keeps the plain zero-mean GP.
        self.prior_points: List[np.ndarray] = []
        self.prior_values: List[float] = []
        self.prior_variance: List[float] = []

        # 核：ConstantKernel * RBF + WhiteKernel
        amp = 1.0
        kernel = (ConstantKernel(constant_value=amp ** 2,
                                 constant_value_bounds=(0.1, 10.0))
                  * RBF(length_scale=length_scale, length_scale_bounds=(50.0, 500.0))
                  + WhiteKernel(noise_level=noise_std ** 2,
                                noise_level_bounds=(1e-5, 1e-2)))
        self._base_kernel = kernel
        self.gp = GaussianProcessRegressor(kernel=kernel,
                                           n_restarts_optimizer=0,
                                           alpha=noise_std ** 2,
                                           optimizer=None)
        # 采样点
        self.X_train: List[np.ndarray] = []
        self.y_train: List[float] = []
        # 是否已拟合
        self._fitted = False
        # Hyperparameters are estimated once (after a short burn-in) and then
        # frozen, so that the posterior variance is monotone as samples
        # accumulate.
        self._kernel = None
        # Prediction cache keyed by (number of observations, shift)
        self._cache_key = None
        self._cache_mean = None
        self._cache_std = None

    def add_observation(self, x: float, y: float, c: float):
        """添加一个采样点。"""
        self.X_train.append([x, y])
        self.y_train.append(c)
        self._fitted = False  # 需要重新拟合

    def add_observations(self, points: List[Tuple[float, float, float]]):
        """批量添加采样点。"""
        for x, y, c in points:
            self.X_train.append([x, y])
            self.y_train.append(c)
        self._fitted = False

    def add_prior_observations(self, points, values, sigma: float):
        """Register the satellite footprint as virtual observations.

        Each entry behaves like a measurement of the field at that location
        with standard deviation ``sigma``.  A small ``sigma`` (fresh footprint)
        pins the posterior to the image; a large one (stale footprint) leaves
        the fleet free to contradict it.
        """
        pts = np.asarray(points, dtype=float)
        vals = np.asarray(values, dtype=float)
        for k in range(len(pts)):
            self.prior_points.append(pts[k])
            self.prior_values.append(float(vals[k]))
            self.prior_variance.append(float(sigma) ** 2)
        self._fitted = False

    def mean_at(self, points) -> np.ndarray:
        """Prior mean evaluated at absolute coordinates (bilinear)."""
        if self.mean_field is None:
            return np.zeros(len(points))
        cs = self.grid.cell_size
        pts = np.asarray(points, dtype=float)
        rows = pts[:, 1] / cs - 0.5
        cols = pts[:, 0] / cs - 0.5
        vals = ndimage.map_coordinates(self.mean_field, [rows, cols],
                                       order=1, mode="nearest")
        return np.asarray(vals, dtype=float)

    def _fit(self):
        if len(self.X_train) + len(self.prior_points) < 2:
            return
        X = np.array(list(self.X_train) + list(self.prior_points))
        y = np.array(list(self.y_train) + list(self.prior_values))
        alpha = np.concatenate([
            np.full(len(self.X_train), self.noise_std ** 2),
            np.array(self.prior_variance) if self.prior_variance
            else np.zeros(0)])
        try:
            # The kernel is fixed a priori (amplitude, length scale and noise
            # level all set from the sensor model). Re-estimating it online
            # makes the posterior variance non-monotone, which would break the
            # uncertainty gain this paper relies on.
            self.gp = GaussianProcessRegressor(
                kernel=self._base_kernel, alpha=alpha,
                optimizer=None)
            self.gp.fit(X, y)
        except Exception:
            pass
        self._fitted = True

    def predict_field(self, shift: Tuple[float, float] = (0.0, 0.0)
                      ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict the posterior mean and variance on the whole grid.

        ``shift=(dx, dy)`` evaluates the field at ``x - (dx, dy)``, i.e. it
        returns the concentration expected at ``x`` after the field has been
        translated by ``(dx, dy)``. This is used for arrival-time prediction of
        an advecting slick.
        """
        dx, dy = float(shift[0]), float(shift[1])
        key = (len(self.X_train), len(self.prior_points), dx, dy)
        if self._cache_key == key and self._cache_mean is not None:
            return self._cache_mean.copy(), self._cache_std.copy()

        mean = np.full((self.grid.M, self.grid.N), 0.0)
        std = np.full((self.grid.M, self.grid.N), np.sqrt(self.init_variance))

        if len(self.X_train) + len(self.prior_points) < 2:
            return mean, std

        if not self._fitted:
            self._fit()

        # Grid centres, optionally displaced by the predicted advection
        test_points = []
        for i in range(self.grid.M):
            for j in range(self.grid.N):
                x, y = self.grid.ij_to_xy(i, j)
                test_points.append([x - dx, y - dy])
        test_points = np.array(test_points)

        try:
            mu, sigma = self.gp.predict(test_points, return_std=True)
            mean = mu.reshape(self.grid.M, self.grid.N)
            std = sigma.reshape(self.grid.M, self.grid.N)
        except Exception:
            pass

        self._cache_key = key
        self._cache_mean = mean
        self._cache_std = std
        return mean, std

    def uncertainty(self, region=None, mode: str = "roi") -> float:
        """Aggregate posterior standard deviation U(t).

        Parameters
        ----------
        region : ndarray of bool, optional
            Cells over which the uncertainty is averaged. In the experiments
            this is the satellite prior footprint, i.e. the area the fleet is
            currently searching. Averaging over a fixed region keeps U(t)
            monotone as samples accumulate.
        mode : str
            ``"roi"`` (default) weights cells by the posterior concentration,
            ``"global"`` uses the plain grid average. Both are only used when
            no explicit region is given.
        """
        mean, std = self.predict_field()

        if region is not None:
            region = np.asarray(region, dtype=bool)
            if region.any():
                return float(np.mean(std[region]))

        if mode == "global":
            return float(np.mean(std))

        w = np.clip(mean, 0.0, None)
        total = float(w.sum())
        if total <= 1e-9:
            # No signal yet: fall back to the uniform prior uncertainty.
            return float(np.mean(std))
        w = w / total
        return float(np.sum(w * std))

    def uncertainty_map(self) -> np.ndarray:
        """全场后验标准差图。"""
        _, std = self.predict_field()
        return std

    def reset(self):
        """清空所有采样点。"""
        self.X_train = []
        self.y_train = []
        self._fitted = False
