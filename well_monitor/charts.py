"""Bokeh charts in one consistent style."""

from __future__ import annotations

import pandas as pd
from bokeh.models import BoxAnnotation, ColumnDataSource, FactorRange, HoverTool, NumeralTickFormatter
from bokeh.plotting import figure
from bokeh.transform import dodge

from well_monitor.config import EVENTS


class Visualizer:
    """Draw all Bokeh charts in one consistent style."""

    BLUE, ORANGE, RED = "#257de0", "#f47230", "#d63a3a"
    INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

    def _figure(self, title: str, x_label: str, y_label: str, **options):
        """Return an empty chart with the common style."""
        settings = {"width": 860, "height": 360, "toolbar_location": "right",
                    "tools": "pan,wheel_zoom,box_zoom,reset,save"}
        plot = figure(title=title or None, x_axis_label=x_label, y_axis_label=y_label, **(settings | options))
        plot.toolbar.active_scroll = None
        plot.toolbar.logo = None
        plot.toolbar.autohide = True
        if title:
            plot.title.text_color = self.INK
            plot.title.text_font_size = "14px"
        plot.outline_line_color = None
        plot.grid.grid_line_color = self.GRID
        plot.axis.axis_line_color = self.GRID
        plot.axis.major_tick_line_color = self.GRID
        plot.axis.minor_tick_line_color = None
        plot.axis.major_label_text_color = self.MUTED
        plot.axis.major_label_text_font_size = "12px"
        plot.axis.axis_label_text_color = self.MUTED
        plot.axis.axis_label_text_font_style = "normal"
        return plot

    def _place_legend(self, plot) -> None:
        """Move the legend above the chart so that it covers no data."""
        plot.add_layout(plot.legend[0], "above")
        plot.legend.orientation = "horizontal"
        plot.legend.border_line_color = None
        plot.legend.label_text_color = self.INK

    def scores_by_test(self, results: pd.DataFrame):
        """Compare the score of both versions for each kind of test."""
        table = results.assign(test=results["test"].str.replace(r", grouping \d", "", regex=True))
        table = table[table["detector"].isin(["First version", "Improved"])]
        table = table.groupby(["test", "detector"])["score"].mean().unstack()
        order = ["New wells", "Known wells, recordings separate", "Known wells, hours mixed"]
        table = table.loc[order].reset_index()
        for name in ("First version", "Improved"):
            table[f"{name} label"] = table[name].map("{:.2f}".format)
        table["test"] = table["test"].str.replace(", ", ",\n")
        source = ColumnDataSource(table)
        plot = self._figure("Score by kind of test", "", "Score", x_range=list(table["test"]), y_range=(0, 1.1), height=340)
        for name, shift, color in (("First version", -0.17, self.ORANGE), ("Improved", 0.17, self.BLUE)):
            plot.vbar(x=dodge("test", shift, range=plot.x_range), top=name, width=0.32, source=source,
                      color=color, legend_label=name)
            plot.text(x=dodge("test", shift, range=plot.x_range), y=name, source=source,
                      text=f"{name} label", text_align="center",
                      text_baseline="bottom", text_font_size="12px", text_color=self.INK, y_offset=-4)
        plot.xgrid.grid_line_color = None
        self._place_legend(plot)
        return plot

    def found_by_event(self, table: pd.DataFrame):
        """Show for every fault type which share of its windows is found on new wells."""
        table = table.sort_values("improved")
        names = [f"{EVENTS[event]} ({wells} well{'s' if wells > 1 else ''})"
                 for event, wells in zip(table["event"], table["wells"])]
        source = ColumnDataSource(table.assign(name=names))
        plot = self._figure("Faults found on new wells, by type", "Share of fault windows found", "",
                            y_range=FactorRange(*names), x_range=(0, 1.03), height=400)
        plot.segment("first_version", "name", "improved", "name", source=source, color=self.GRID, line_width=3)
        plot.scatter("first_version", "name", source=source, size=11, color=self.ORANGE, legend_label="First version")
        plot.scatter("improved", "name", source=source, size=11, color=self.BLUE, legend_label="Improved")
        plot.add_tools(HoverTool(tooltips=[("Fault", "@name"), ("First version", "@first_version{0%}"),
                                           ("Improved", "@improved{0%}")]))
        plot.xaxis.formatter = NumeralTickFormatter(format="0%")
        plot.ygrid.grid_line_color = None
        plot.yaxis.major_label_text_color = self.INK
        self._place_legend(plot)
        return plot

    def false_alarms_by_age(self, table: pd.DataFrame):
        """Show how the share of false alarms changes with the time since learning."""
        source = ColumnDataSource(table.assign(label=[f"{value:.0%}" for value in table["false_alarms"]]))
        plot = self._figure("False alarms by time since learning", "Time since the well was learned (up to)",
                            "Normal windows with a false alarm", x_range=list(table["age"]),
                            y_range=(0, table["false_alarms"].max() * 1.15), height=340)
        plot.vbar("age", top="false_alarms", width=0.65, source=source, color=self.BLUE)
        plot.text("age", "false_alarms", text="label", source=source, text_align="center",
                  text_baseline="bottom", text_font_size="12px", text_color=self.INK, y_offset=-2)
        plot.add_tools(HoverTool(tooltips=[("False alarms", "@label"), ("Windows", "@windows"), ("Wells", "@wells")]))
        plot.yaxis.formatter = NumeralTickFormatter(format="0%")
        plot.xgrid.grid_line_color = None
        return plot

    def false_alarms_by_well(self, table: pd.DataFrame):
        """Show the share of false alarms of every well, learned once and learned again."""
        table = table.sort_values("once", ascending=False)
        names = [well[-2:] for well in table["well"]]
        source = ColumnDataSource(table.assign(name=names))
        plot = self._figure("False alarms by well", "Well", "Normal windows with a false alarm",
                            x_range=names, y_range=(0, 1.03), height=340)
        plot.segment("name", "once", "name", "again", source=source, color=self.GRID, line_width=3)
        plot.scatter("name", "once", source=source, size=9, color=self.ORANGE, legend_label="Learned once")
        plot.scatter("name", "again", source=source, size=9, color=self.BLUE, legend_label="Learned again after 30 days")
        plot.add_tools(HoverTool(tooltips=[("Well", "@well"), ("Once", "@once{0%}"), ("Again", "@again{0%}")]))
        plot.yaxis.formatter = NumeralTickFormatter(format="0%")
        plot.xaxis.major_label_orientation = "vertical"
        plot.xgrid.grid_line_color = None
        self._place_legend(plot)
        return plot

    def _shade(self, plot, periods, color: str, alpha: float) -> None:
        """Shade periods of time behind the data."""
        for start, end in periods:
            plot.add_layout(BoxAnnotation(left=start, right=end, fill_color=color, fill_alpha=alpha,
                                          line_color=None, level="underlay"))

    @staticmethod
    def periods(judgements: pd.DataFrame, column: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        """Return start and end of each unbroken run of windows for which the column is true."""
        step = pd.Timedelta(minutes=30)
        run = (judgements[column] != judgements[column].shift()).cumsum()
        return [(part["end"].iloc[0] - step, part["end"].iloc[-1])
                for _, part in judgements.groupby(run) if part[column].iloc[0]]

    def judgement_timeline(self, judgements: pd.DataFrame, title: str, show_truth: bool = True):
        """Show fault probability and alarm limit of one recording. Labelled faults are shaded."""
        plot = self._figure(title, "", "Fault probability", x_axis_type="datetime", y_range=(0, 1.03), height=300)
        if show_truth:
            self._shade(plot, self.periods(judgements, "fault"), self.RED, 0.10)
            self._shade(plot, self.periods(judgements, "learn"), self.MUTED, 0.14)
        source = ColumnDataSource(judgements[["end", "probability", "alarm_limit"]], name="judgements")
        alarms = ColumnDataSource(judgements[judgements["alarm"]][["end", "probability"]], name="alarms")
        plot.line("end", "probability", source=source, color=self.BLUE, line_width=2, legend_label="Fault probability")
        plot.line("end", "alarm_limit", source=source, color=self.INK, line_width=1.5, line_dash="dashed",
                  legend_label="Alarm limit of this well")
        plot.scatter("end", "probability", source=alarms, color=self.ORANGE, size=8, legend_label="Alarm")
        plot.add_tools(HoverTool(tooltips=[("Time", "@end{%F %H:%M}"), ("Probability", "@probability{0.00}")],
                                 formatters={"@end": "datetime"}))
        self._place_legend(plot)
        return plot

    def sensor_timeline(self, minutes: pd.DataFrame, sensors: dict[str, str], title: str, x_range=None):
        """Show some pressures of one recording in bar."""
        options = {"x_range": x_range} if x_range is not None else {}
        plot = self._figure(title, "", "Pressure (bar)", x_axis_type="datetime", height=260, **options)
        source = ColumnDataSource(minutes, name="sensors")
        for (sensor, name), color in zip(sensors.items(), (self.BLUE, self.ORANGE, self.INK)):
            plot.line("timestamp", sensor, source=source, color=color, line_width=2, legend_label=name)
        self._place_legend(plot)
        return plot
