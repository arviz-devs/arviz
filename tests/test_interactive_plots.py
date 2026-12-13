# Copyright ArviZ contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for interactive plotting features (issue #719).

Interactive features such as the ``hover`` visual of ``plot_khat`` (the successor
of the ``hover_label`` option added in PR #700) only run their handler code when
the user hovers over a point with the mouse, which normally requires a GUI
backend. These tests instead fake the hover action: they dispatch a synthetic
``motion_notify_event`` MouseEvent through the figure canvas callbacks, so the
real hover handler executes headlessly under the Agg backend.

They are marked ``interactive`` and need the matplotlib extra. Run them with
``pytest -m interactive`` or ``tox -e test-interactive``; in environments
without matplotlib they are skipped.
"""

import pytest

matplotlib = pytest.importorskip(
    "matplotlib", reason="interactive plot tests require matplotlib (arviz[matplotlib])"
)
matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402
import xarray as xr  # noqa: E402
from arviz_stats import ELPDData  # noqa: E402
from matplotlib.backend_bases import MouseEvent  # noqa: E402
from matplotlib.text import Annotation  # noqa: E402

import arviz as az  # noqa: E402

pytestmark = pytest.mark.interactive

KHATS = [0.1, 0.5, 0.9, 0.2]
OBS_LABELS = ["a_obs", "b_obs", "c_obs", "d_obs"]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _make_elpd_data():
    pareto_k = xr.DataArray(
        KHATS,
        dims=["obs_dim"],
        coords={"obs_dim": OBS_LABELS},
        name="pareto_k",
    )
    return ELPDData(
        elpd=-10.0,
        se=1.0,
        p=1.0,
        n_samples=100,
        n_data_points=len(KHATS),
        scale="log",
        warning=False,
        good_k=0.7,
        pareto_k=pareto_k,
    )


def _plot_khat_with_hover(**kwargs):
    kwargs.setdefault("backend", "matplotlib")
    pc = az.plot_khat(_make_elpd_data(), **kwargs)
    fig = pc.viz["figure"].item()
    assert len(fig.axes) == 1
    fig.canvas.draw()
    return fig, fig.axes[0]


def _fake_hover(fig, ax, x, y):
    """Dispatch a synthetic mouse-motion event at data coordinates ``(x, y)``."""
    x_disp, y_disp = ax.transData.transform((x, y))
    event = MouseEvent("motion_notify_event", fig.canvas, x_disp, y_disp)
    fig.canvas.callbacks.process("motion_notify_event", event)


def _hover_annotations(ax):
    return [text for text in ax.texts if isinstance(text, Annotation)]


@pytest.mark.parametrize(
    ("hover_format", "expected"),
    [
        ("{index}|{label}|{value:.3f}", "1|b_obs|0.500"),
        ("{index}: {label}", "1: b_obs"),
        ("{label}={value:.2f}", "b_obs=0.50"),
    ],
)
def test_plot_khat_hover_label_shows_on_faked_hover(hover_format, expected):
    """Hovering a point shows its formatted label without a GUI backend."""
    fig, ax = _plot_khat_with_hover(
        visuals={"hover": True},
        hover_format=hover_format,
    )

    (annot,) = _hover_annotations(ax)
    assert not annot.get_visible()
    assert annot.get_text() == ""

    # Fake hovering over the second data point (x=1, khat=0.5).
    _fake_hover(fig, ax, 1, KHATS[1])

    assert annot.get_visible()
    assert annot.get_text() == expected


def test_plot_khat_hover_updates_and_hides_on_faked_hover():
    """Moving to another point updates the label; moving away hides it."""
    fig, ax = _plot_khat_with_hover(
        visuals={"hover": True},
        hover_format="{index}|{label}|{value:.3f}",
    )
    (annot,) = _hover_annotations(ax)

    _fake_hover(fig, ax, 1, KHATS[1])
    assert annot.get_visible()
    assert annot.get_text() == "1|b_obs|0.500"

    _fake_hover(fig, ax, 2, KHATS[2])
    assert annot.get_visible()
    assert annot.get_text() == "2|c_obs|0.900"

    # A position inside the axes but away from every point hides the label.
    _fake_hover(fig, ax, 1.5, 0.7)
    assert not annot.get_visible()


def test_plot_khat_no_hover_annotation_by_default():
    """Without ``visuals={"hover": ...}`` fake hovering shows no label."""
    fig, ax = _plot_khat_with_hover()

    assert _hover_annotations(ax) == []

    _fake_hover(fig, ax, 1, KHATS[1])

    assert _hover_annotations(ax) == []
