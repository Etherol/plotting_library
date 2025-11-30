# %%
from abc import ABC, abstractmethod
from typing import Any
import pandas as pd
import plotly.graph_objects as go
import plotly.subplots as sp

DEFAULT_HEIGHT = 1000
DEFAULT_WIDTH = 1400

PLOTLY_CFG = {
    "toImageButtonOptions": {"format": "png", "filename": "plot"},
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],  # Remove lasso and box select
    "displaylogo": False,
}

__all__ = ["PlotLine", "PlotHistogram", "PlotBar", "PlotPie", "PlotScatter", "Subplots", "plot_xy", "plots"]


def _apply_layout(fig: go.Figure, **kwargs) -> go.Figure:
    """
    Apply custom layout settings to a figure.

    Args:
        fig: Plotly Figure object to update
        **kwargs: Layout settings (title, xaxis_title, yaxis_title, height, width, barmode, etc.)

    Returns:
        The modified Figure object with layout applied
    """
    layout_kwargs = {k: v for k, v in kwargs.items() if k in ["title", "xaxis_title", "yaxis_title", "height", "width", "barmode"]}
    fig.update_layout(**layout_kwargs)
    return fig


def _save_figure(fig: go.Figure, save_path: str) -> None:
    """
    Save a figure as JPG.

    Args:
        fig: Plotly Figure object to save
        save_path: Path where to save the figure (should end with .jpg)
    """
    fig.write_image(save_path, format="jpg")


def _prepare_df_for_historical(df: pd.DataFrame, x: str | None) -> tuple[str, pd.DataFrame]:
    """
    Reset the index and determine the x axis if not present
    """
    df1 = df.copy()
    if len(df1.index.names) > 0:
        df1 = df1.reset_index()
    if x == None:
        if not df1.index.name is None:
            x = df1.index.name  # type: ignore
        elif "date" in df1.columns:
            x = "date"
        else:
            raise ValueError("Could not determine the col to use for the x axis")
    return x, df1  # type: ignore


def _rebase_series(serie: pd.Series) -> pd.Series:
    """
    Used to rebase the serie at 1 on the first day not null
    """
    not_na = serie.notna()
    if not not_na.any():
        raise ValueError(f"Series {serie.name} is null - Cannot be rebased")
    pivot = serie[not_na].to_list()[0]
    if pivot <= 0:
        raise ValueError(f"Series {serie.name} first non null value is O or negative (val={pivot}) cannot be rebased")
    return serie.copy() / pivot


class AbstractPlot(ABC):
    """
    Abstract base class for all plotting operations.
    Defines the interface that all plot types must implement.
    """

    def __init__(self, height: int = DEFAULT_HEIGHT, width: int = DEFAULT_WIDTH):
        self.height = height
        self.width = width
        self.fig = None

    @abstractmethod
    def plot(self, save_path: str | None = None) -> None:
        """
        Abstract method to create and display a plot.
        Must be implemented by subclasses.
        """
        pass


class OnePlot(AbstractPlot):
    """
    Abstract class for single plot types.
    Inherits from AbstractPlot and defines the plot interface.
    Subclasses implement their own __init__ for plot-specific initialization.
    """

    def __init__(self, df: pd.DataFrame, height: int = DEFAULT_HEIGHT, width: int = DEFAULT_WIDTH):
        self.df = df
        super().__init__(height, width)

    @abstractmethod
    def _build_figure(self) -> go.Figure:
        """
        Abstract method to build the figure without displaying it.
        Must be implemented by subclasses.
        """
        pass

    def plot(self, save_path: str | None = None) -> None:
        """
        Create and display a line plot.

        Args:
            save_path: Optional path to save the figure as JPG
        """
        self.fig = self._build_figure()
        self.fig.show(config=PLOTLY_CFG)
        if save_path:
            _save_figure(self.fig, save_path)


class PlotLine(OnePlot):
    """
    Concrete class for creating line plots.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        x: str | None = None,
        ys: str | list[str] | None = None,
        height: int = DEFAULT_HEIGHT,
        width: int = DEFAULT_WIDTH,
        rebase: bool = False,
        multi_axis: bool = False,
        **kwargs,
    ):
        """
        Initialize a line plot.

        Args:
            df: DataFrame containing the data
            x: Column name for x-axis
            ys: Column name(s) for y-axis (can be string or list of strings)
            **kwargs: Additional arguments for plot customization
        """
        self.kwargs = kwargs
        self.multi_axis = multi_axis
        x, df = _prepare_df_for_historical(df, x)

        if ys is None:
            ys = [e for e in list(df.columns) if not e in x]  # type: ignore
        if rebase:
            df[ys] = df[ys].apply(_rebase_series, axis=0)

        self.x = x
        self.ys = ys if isinstance(ys, list) else [ys]
        super().__init__(df, height, width)

    def _build_figure(self) -> go.Figure:
        """Build and return the figure without displaying it."""
        fig = go.Figure()

        for y_col in self.ys:
            fig.add_trace(go.Scatter(x=self.df[self.x], y=self.df[y_col], mode="lines", name=y_col))

        fig = _apply_layout(fig, height=self.height, width=self.width, **self.kwargs)
        return fig


class PlotHistogram(OnePlot):
    """
    Concrete class for creating histogram plots.
    """

    def __init__(self, df: pd.DataFrame, ys: str | list[str], height: int = DEFAULT_HEIGHT, width: int = DEFAULT_WIDTH, **kwargs):
        """
        Initialize a histogram plot.

        Args:
            df: DataFrame containing the data
            ys: Column name(s) to create histograms for
            **kwargs: Additional arguments for plot customization
        """
        self.ys = ys if isinstance(ys, list) else [ys]
        self.kwargs = kwargs

        super().__init__(df, height, width)

    def _build_figure(self) -> go.Figure:
        """Build and return the figure without displaying it."""
        fig = go.Figure()

        for y_col in self.ys:
            fig.add_trace(go.Histogram(x=self.df[y_col], name=y_col, opacity=0.7))

        fig = _apply_layout(fig, height=self.height, width=self.width, **self.kwargs)
        return fig


class PlotBar(OnePlot):
    """
    Concrete class for creating bar charts.
    """

    def __init__(self, df: pd.DataFrame, x: str, ys: str | list[str], height: int = DEFAULT_HEIGHT, width: int = DEFAULT_WIDTH, **kwargs):
        """
        Initialize a bar chart.

        Args:
            df: DataFrame containing the data
            x: Column name for x-axis (categories)
            ys: Column name(s) for y-axis (values)
            **kwargs: Additional arguments for plot customization
        """
        self.x = x
        self.ys = ys if isinstance(ys, list) else [ys]
        self.kwargs = kwargs
        super().__init__(df, height, width)

    def _build_figure(self) -> go.Figure:
        """Build and return the figure without displaying it."""
        fig = go.Figure()

        for y_col in self.ys:
            fig.add_trace(go.Bar(x=self.df[self.x], y=self.df[y_col], name=y_col))

        fig = _apply_layout(fig, height=self.height, width=self.width, **self.kwargs)
        return fig


class PlotPie(OnePlot):
    """
    Concrete class for creating pie charts.
    """

    def __init__(self, df: pd.DataFrame, labels: str, values: str, height: int = DEFAULT_HEIGHT, width: int = DEFAULT_WIDTH, **kwargs):
        """
        Initialize a pie chart.

        Args:
            df: DataFrame containing the data
            labels: Column name for pie slice labels
            values: Column name for pie slice values
            **kwargs: Additional arguments for plot customization
        """
        self.labels = labels
        self.values = values
        self.kwargs = kwargs
        super().__init__(df, height, width)

    def _build_figure(self) -> go.Figure:
        """Build and return the figure without displaying it."""
        fig = go.Figure()

        fig.add_trace(go.Pie(labels=self.df[self.labels], values=self.df[self.values], name=self.values))

        fig = _apply_layout(fig, height=self.height, width=self.width, **self.kwargs)
        return fig


class PlotScatter(OnePlot):
    """
    Concrete class for creating scatter plots.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        x: str,
        ys: str | list[str],
        height: int = DEFAULT_HEIGHT,
        width: int = DEFAULT_WIDTH,
        **kwargs,
    ):
        """
        Initialize a scatter plot.

        Args:
            df: DataFrame containing the data
            x: Column name for x-axis
            ys: Column name(s) for y-axis (can be string or list of strings)
            **kwargs: Additional arguments for plot customization
        """
        self.x = x
        self.ys = ys if isinstance(ys, list) else [ys]
        self.kwargs = kwargs
        super().__init__(df, height, width)

    def _build_figure(self) -> go.Figure:
        """Build and return the figure without displaying it."""
        fig = go.Figure()

        for y_col in self.ys:
            fig.add_trace(go.Scatter(x=self.df[self.x], y=self.df[y_col], mode="markers", name=y_col))

        fig = _apply_layout(fig, height=self.height, width=self.width, **self.kwargs)
        return fig


class Subplots(AbstractPlot):
    """
    Class for managing multiple subplots.
    Can be initialized with OnePlot objects or dictionary configuration.
    """

    def __init__(
        self,
        plots: dict[str, OnePlot | dict[str, Any]],
        rows: int | None = None,
        cols: int = 2,
        title: str | None = None,
        height: int = DEFAULT_HEIGHT,
        width: int = DEFAULT_WIDTH,
    ):
        """
        Initialize subplots.

        Args:
            plots: Dictionary where keys are subplot titles and values are either:
                   - OnePlot objects (PlotLine, PlotHistogram, PlotScatter)
                   - Configuration dictionaries with 'type', 'df', 'x', 'y', etc.
            rows: Number of rows in subplot grid (auto-calculated if None)
            cols: Number of columns in subplot grid (auto-calculated if None)
        """
        self.plots_config = plots
        self.plot_objects = {}
        self.rows = rows
        self.cols = cols
        self.title = title
        self.fig = None
        super().__init__(height, width)
        # Convert dict configs to OnePlot objects if needed
        self._normalize_plots()

    def _normalize_plots(self) -> None:
        """
        Convert dictionary configurations to OnePlot objects.
        """
        for key, value in self.plots_config.items():
            if isinstance(value, OnePlot):
                self.plot_objects[key] = value
            elif isinstance(value, dict):
                plot_type = value.get("type", "line").lower()
                df = value.get("df")

                # Extract additional kwargs
                kwargs = {k: v for k, v in value.items() if k not in ["type", "df", "x", "ys", "labels", "values"]}

                if plot_type == "line":
                    x = value.get("x")
                    ys = value.get("ys")
                    self.plot_objects[key] = PlotLine(df, x=x, ys=ys, **kwargs)  # type: ignore
                elif plot_type == "histogram":
                    x = value.get("x")
                    ys = value.get("ys")
                    self.plot_objects[key] = PlotHistogram(df, x=x, ys=ys, **kwargs)  # type: ignore
                elif plot_type == "scatter":
                    x = value.get("x")
                    ys = value.get("ys")
                    self.plot_objects[key] = PlotScatter(df, x=x, ys=ys, **kwargs)  # type: ignore
                elif plot_type == "bar":
                    x = value.get("x")
                    ys = value.get("ys")
                    self.plot_objects[key] = PlotBar(df, x=x, ys=ys, **kwargs)  # type: ignore
                elif plot_type == "pie":
                    labels = value.get("labels")
                    values = value.get("values")
                    self.plot_objects[key] = PlotPie(df, labels=labels, values=values, **kwargs)  # type: ignore
                else:
                    raise ValueError(f"Unknown plot type: {plot_type}")

    def _calculate_grid(self) -> tuple:
        """
        Calculate optimal grid dimensions if not provided.
        """
        if self.rows is not None and self.cols is not None:
            return self.rows, self.cols

        num_plots = len(self.plot_objects)

        if num_plots == 1:
            return 1, 1
        elif num_plots == 2:
            return 1, 2
        elif num_plots <= 4:
            return 2, 2
        elif num_plots <= 6:
            return 2, 3
        else:
            cols = 3
            rows = (num_plots + cols - 1) // cols
            return rows, cols

    def plot(self, save_path: str | None = None) -> None:
        """
        Create and display subplots combining all plot objects.
        Reuses the _build_figure() method from each plot to ensure consistent layout application.

        Args:
            save_path: Optional path to save the figure as JPG
        """
        rows, cols = self._calculate_grid()

        # Create subplot figure with reduced spacing
        self.fig = sp.make_subplots(
            rows=rows,
            cols=cols,
            subplot_titles=list(self.plot_objects.keys()),
            horizontal_spacing=0.02,
            vertical_spacing=0.08,
        )

        # Add traces from each plot object using their _build_figure method
        plot_index = 0
        for title, plot_obj in self.plot_objects.items():
            row = (plot_index // cols) + 1
            col = (plot_index % cols) + 1

            # Build the figure for this plot object (includes traces and layout)
            fig = plot_obj._build_figure()

            # Add all traces from the built figure to the subplot
            # Each trace gets its own legend group per subplot
            for trace_idx, trace in enumerate(fig.data):
                # trace.showlegend = True
                trace.legendgroup = f"{title}{plot_index}"
                if trace_idx == 0:
                    fig.data[0].legendgrouptitle.text = title
                self.fig.add_trace(trace, row=row, col=col)

            plot_index += 1

        # Update layout with grouped legends
        self.fig.update_layout(
            width=self.width,
            height=self.height,
            showlegend=True,
            legend=dict(orientation="v", yanchor="top", y=0.99, xanchor="left", x=1.01),
            title=self.title,
        )

        self.fig.show(config=PLOTLY_CFG, height=self.height, width=self.width)
        if save_path:
            _save_figure(self.fig, save_path)


def plot_xy(
    df: pd.DataFrame,
    x: str | None = None,
    ys: str | list[str] | None = None,
    title: None | str = None,
    multi_axis: bool = False,
    rebase: bool = False,
):
    PlotLine(df, x, ys, title=title, rebase=rebase, multi_axis=multi_axis).plot()


PlotTypes = PlotLine | PlotBar | PlotHistogram | PlotScatter | PlotPie | OnePlot


def plots(
    cfg: dict[str, PlotTypes | dict[str, Any]],
    rows: int | None = None,
    cols: int = 2,
    title: str | None = None,
    height: int = DEFAULT_HEIGHT,
    width: int = DEFAULT_WIDTH,
):
    obj = Subplots(plots=cfg, title=title, cols=cols, rows=rows, height=height, width=width)  # type: ignore
    obj.plot()


# Example usage:
if __name__ == "__main__":
    import numpy as np

    # Create sample data
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=100)
    df = pd.DataFrame(
        {"date": dates, "y1": 10 + np.cumsum(np.random.randn(100)), "y2": 5 + np.cumsum(np.random.randn(100)), "value": np.random.rand(100) * 100}
    )
    categories = pd.DataFrame({"category": ["A", "B", "C", "D", "E"], "sales": [100, 150, 120, 200, 180], "revenue": [1000, 1500, 1200, 2000, 1800]})

    # Example 1: Single Line Plot
    # print("Creating single line plot...")
    # plot_line = PlotLine(df, x="date", ys=["y1", "y2"])
    plot_xy(df, x="date", ys=["y1", "y2"])
    # plot_line.plot()

    # Example 2: Subplots from OnePlot Objects
    # print("Creating subplots from OnePlot objects...")
    # subplots_obj = Subplots(
    #     {
    #         "Line Plot": PlotLine(df.set_index("date"), ys=["y1", "y2"], rebase=False),
    #         "Scatter Plot": PlotScatter(df, x="y1", ys=["y2"]),
    #         "Histogram": PlotHistogram(df, ys=["y1", "y2"]),
    #         "BarTest": PlotBar(categories, x="category", ys=["sales", "revenue"]),
    #         # "PieChart": PlotPie(categories, labels="category", values="sales"),
    #     },
    #     title="Test",
    # )
    # subplots_obj.plot()

    # plots(
    #     {
    #         "Line Plot": PlotLine(df.set_index("date"), ys=["y1", "y2"], rebase=False),
    #         "Scatter Plot": PlotScatter(df, x="y1", ys=["y2"]),
    #         "Histogram": PlotHistogram(df, ys=["y1", "y2"]),
    #         "BarTest": PlotBar(categories, x="category", ys=["sales", "revenue"]),
    #         # "PieChart": PlotPie(categories, labels="category", values="sales"),
    #     },
    #     title="Test",
    # )

    # # Example 3: Subplots from Dictionary Configuration
    # print("Creating subplots from dict config...")
    # subplots_dict = Subplots(
    #     {
    #         "line": {"type": "line", "df": df, "x": "date", "ys": ["y1", "y2"]},
    #         "scatter": {"type": "scatter", "df": df, "x": "y1", "ys": ["y2"]},
    #         "histogram": {"type": "histogram", "df": df, "x": "date", "ys": ["y1", "y2"]},
    #         "bar": {"type": "bar", "df": categories, "x": "category", "ys": ["sales", "revenue"]},
    #     }
    # )
    # subplots_dict.plot()

    plots(
        {
            "line": {"type": "line", "df": df, "x": "date", "ys": ["y1", "y2"]},
            "scatter": {"type": "scatter", "df": df, "x": "y1", "ys": ["y2"]},
            "histogram": {"type": "histogram", "df": df, "x": "date", "ys": ["y1", "y2"]},
            "bar": {"type": "bar", "df": categories, "x": "category", "ys": ["sales", "revenue"]},
        },
        title="Test",
    )
