import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import QuadMesh


class MixingSimulator:
    """Generate a frozen flow field from the parameters given to the constructor,
    and run an advection-diffusion simulation of the fluid.
    """

    def __init__(
        self,
        n_blades: int = 10,
        blade_length: float = 10,
        stagger_amount: float = 0,
        eps_radius: float = 10,
        n_layers=2,
        grid_size: int = 50,
    ):
        self._grid_size = grid_size
        self._Y, self._X = np.meshgrid(np.arange(grid_size), np.arange(grid_size))

        # Initialization for the advection-diffusion simulation
        self._diff = 0.1
        self._dx = 1.0
        self._c: np.ndarray | None = None
        self._std: list[float] = []

        # Initialization for the fluid velocity
        self._target_urms = 1.0  # m/s
        self._u: np.ndarray | None = None
        self._v: np.ndarray | None = None
        self._set_velocity_field(
            n_blades, blade_length, stagger_amount, eps_radius, n_layers
        )

    def _set_velocity_field(
        self,
        n_blades: int = 10,
        blade_length: float = 10,
        stagger_amount: float = 0,
        eps_radius: float = 10,
        n_layers=2,
    ) -> None:
        """Generate a frozen flow field with unit u_rms."""
        u_total = np.zeros_like(self._X, dtype=float)
        v_total = np.zeros_like(self._Y, dtype=float)

        for i in range(1, n_layers + 1):
            for j in range(n_blades * i):
                # Alternate the sign of the angle offset on adjacent blades
                # Angle between the vortex-like structures of each layer
                stagger = (-1) ** j * stagger_amount * np.pi / (20 * n_blades * i)
                theta = 2 * np.pi * j / n_blades / i + stagger
                # Center coordinates of the vortex-like structures of each layer
                bx = self._grid_size / 2 + i * blade_length * np.cos(theta)
                by = self._grid_size / 2 + i * blade_length * np.sin(theta)

                dx = self._X - bx
                dy = self._Y - by
                r2 = dx**2 + dy**2

                factor = (-1) ** i * np.exp(-r2 / (2 * eps_radius**2))

                u_total += -factor * dy
                v_total += factor * dx
        urms = np.sqrt(0.5 * (u_total.std() ** 2 + v_total.std() ** 2))
        u = u_total * self._target_urms / urms
        v = v_total * self._target_urms / urms
        self._u = u
        self._v = v
        # Fixed time step for the frozen flow field
        self._dt = 0.3 * self._dx / max(np.abs(u).max(), np.abs(v).max())

    def _initialize_concentration(self) -> np.ndarray:
        x_center = self._grid_size / 2
        y_center = self._grid_size / 4
        radius = self._grid_size / 8
        return (
            np.sqrt((self._X - x_center) ** 2 + (self._Y - y_center) ** 2) < radius
        ).astype(float)

    @property
    def initial_mean(self) -> float:
        return float(self._initialize_concentration().mean())

    def _step(self):
        def apply_neumann_bc(c) -> None:
            c[:, 0] = c[:, 1]
            c[:, -1] = c[:, -2]
            c[0, :] = c[1, :]
            c[-1, :] = c[-2, :]

        assert self._u is not None
        assert self._v is not None
        assert self._c is not None

        dx = dy = self._dx
        dt = self._dt

        # Advection term (first-order upwind)
        adv_x = np.zeros_like(self._c)
        adv_y = np.zeros_like(self._c)
        pos_u = self._u[1:-1, 1:-1] > 0
        neg_u = ~pos_u
        adv_x[1:-1, 1:-1] = pos_u * (
            self._u[1:-1, 1:-1] * (self._c[1:-1, 1:-1] - self._c[0:-2, 1:-1]) / dx
        ) + neg_u * (
            self._u[1:-1, 1:-1] * (self._c[2:, 1:-1] - self._c[1:-1, 1:-1]) / dx
        )
        pos_v = self._v[1:-1, 1:-1] > 0
        neg_v = ~pos_v
        adv_y[1:-1, 1:-1] = pos_v * (
            self._v[1:-1, 1:-1] * (self._c[1:-1, 1:-1] - self._c[1:-1, 0:-2]) / dy
        ) + neg_v * (
            self._v[1:-1, 1:-1] * (self._c[1:-1, 2:] - self._c[1:-1, 1:-1]) / dy
        )

        # Diffusion term (second-order central)
        diff = self._diff * (
            (self._c[2:, 1:-1] - 2 * self._c[1:-1, 1:-1] + self._c[:-2, 1:-1]) / dx**2
            + (self._c[1:-1, 2:] - 2 * self._c[1:-1, 1:-1] + self._c[1:-1, :-2]) / dy**2
        )

        # Time evolution
        self._c[1:-1, 1:-1] += dt * (-adv_x[1:-1, 1:-1] - adv_y[1:-1, 1:-1] + diff)

        # Neumann boundary condition
        apply_neumann_bc(self._c)

        # Reinitialize the concentration
        self._c = np.clip(self._c, 0, 1)
        self._c = self._c * self.initial_mean / self._c.mean()

    def simulate(self, time: float = 50.0, num_frames=100) -> float:
        """Run the advection-diffusion simulation for the physical time `time` and
        return the standard deviation of the final concentration.
        The method converts `time` to `max(1, round(time / self._dt))` steps.
        `plot_evolution()` draws the record nearest to 0.0, 0.1, 0.2, 0.4, and 1.0 times
        `time`. If `time` is shorter than 10, adjacent plots can show the same step.
        Set `num_frames` to a multiple of 10.
        """
        n_steps = max(1, round(time / self._dt))
        # Use the step nearest to each target time as the record point
        snap_steps: dict[int, float] = {0: 0.0}
        for i in range(1, num_frames + 1):
            t = time * i / num_frames
            snap_steps[min(n_steps, max(1, round(t / self._dt)))] = t
        self._c = self._initialize_concentration()
        assert self._c is not None
        self._c_hist: dict[float, tuple[float, np.ndarray]] = {
            0.0: (self._c.std(), self._c.copy())
        }

        for ts in range(n_steps):
            self._step()
            assert self._c is not None
            c_std = self._c.std()
            self._std.append(c_std)
            if ts + 1 in snap_steps:
                self._c_hist[snap_steps[ts + 1]] = (c_std, self._c.copy())

        return c_std

    def plot_evolution(self) -> None:
        """Plot the time evolution of the concentration."""

        def plot(t: float, ax) -> QuadMesh:
            i = min(self._c_hist, key=lambda k: abs(k - t))
            mesh = ax.pcolormesh(
                self._X,
                self._Y,
                self._c_hist[i][1],
                cmap="gray_r",
                vmin=0,
                vmax=0.5,
            )
            # The title shows the requested time. The plot shows the concentration field of the nearest record.
            ax.set_title(f"t = {t:g}", fontsize=8)
            ax.annotate(
                f"std: {self._c_hist[i][0]:.3f}",
                xy=(0.05, 0.85),
                xycoords="axes fraction",
                fontsize=8,
            )
            ax.set_aspect("equal")
            ax.set_xlim(0, self._grid_size)
            ax.set_ylim(0, self._grid_size)
            ax.set_xticks([])
            ax.set_yticks([])
            return mesh

        t_end = max(self._c_hist)
        times = [t_end * f for f in (0.0, 0.1, 0.2, 0.4, 1.0)]
        fig, axes = plt.subplots(1, len(times), figsize=(1.5 * len(times), 1.5))
        for t, ax in zip(times, axes, strict=True):
            plot(t, ax)

        plt.show()
        plt.close(fig)
