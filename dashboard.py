"""Replay recordings of oil wells and show the results of the detectors in a local Panel dashboard.

The layout follows the example "Model Serving Monitor" in the app gallery of Panel
(https://panel.holoviz.org/gallery/model_serving_monitor.html).

Usage:
    python dashboard.py
    python dashboard.py --port 5010
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
import panel as pn
import param
from bokeh.models import BoxAnnotation

from well_monitor.charts import Visualizer
from well_monitor.config import DATA_DIR, DATABASE_URL, EVENTS, RELEARN_DAYS, RESULTS_DIR, SENSOR_NAMES, SENSORS
from well_monitor.database import DatabaseManager
from well_monitor.exceptions import DatabaseError, WellMonitorError
from well_monitor.recordings import RealWells

pn.extension("tabulator", notifications=True, sizing_mode="stretch_width")

PRESSURES = {"P-PDG": "Downhole", "P-TPT": "Wellhead", "P-MON-CKP": "Before the choke"}
PASCAL_PER_BAR = 1e5


class DashboardData:
    """Recorded values, judgements and results that the dashboard displays."""

    TEST = "New wells, grouping 1"  # the judging detector never saw the well that is shown

    def __init__(self, windows: pd.DataFrame, judgements: pd.DataFrame, minutes: pd.DataFrame,
                 tables: dict[str, pd.DataFrame]):
        """Store the windows, one judgement per window and detector, and the recorded values."""
        self.windows = windows
        self.judgements = judgements
        self.tables = tables
        self._minutes = dict(list(minutes.groupby("file", observed=True)))
        self.usual = self._usual_values()

    @classmethod
    def load(cls) -> DashboardData:
        """Read the saved results of main.py and the recordings."""
        database = DatabaseManager(DATABASE_URL)
        try:
            windows = database.query("SELECT * FROM windows ORDER BY window_id")
            judgements = database.query("SELECT judgements.*, results.detector FROM judgements JOIN results USING (run_id) "
                                        "WHERE results.test = :test", test=cls.TEST)
            tables = {name: database.query(f"SELECT * FROM {name}")
                      for name in ("results", "found_by_event", "false_alarms_by_age")}
        finally:
            database.close()
        if judgements.empty:
            raise DatabaseError("the database holds no results, run main.py first")
        windows["end"] = pd.to_datetime(windows["end"])
        windows[["learn", "scored"]] = windows[["learn", "scored"]].astype(bool)
        judgements["alarm"] = judgements["alarm"].astype(bool)
        tables["by_well"] = pd.read_csv(RESULTS_DIR / "false_alarms_by_well.csv")
        return cls(windows, judgements, RealWells(DATA_DIR).minutes(), tables)

    def _last_hour(self, file: str, end: pd.Timestamp) -> pd.Series:
        """Return the mean of every sensor during the hour before a moment."""
        table = self._minutes[file]
        inside = (table["timestamp"] > end - pd.Timedelta(hours=1)) & (table["timestamp"] <= end)
        return table.loc[inside, SENSORS].mean()

    def _usual_values(self) -> pd.DataFrame:
        """Return the usual sensor values of every well during its learning period."""
        learn = self.windows[self.windows["learn"]]
        hours = [self._last_hour(row.file, row.end) for row in learn.itertuples()]
        return pd.DataFrame(hours, index=learn["well"]).groupby(level=0).median()

    def recordings(self, well: str) -> pd.DataFrame:
        """Return the recordings of a well that contain scored windows, in order of time."""
        table = self.windows[(self.windows["well"] == well) & self.windows["scored"]]
        result = table.groupby("file").agg(start=("end", "min"), windows=("end", "size"),
                                           event=("event", "max"), days=("days", "max"))
        return result.sort_values("start").reset_index()

    def recording(self, file: str, detector: str) -> pd.DataFrame:
        """Return all windows of a recording together with the judgements of one detector."""
        table = self.windows[self.windows["file"] == file].sort_values("end")
        chosen = self.judgements[self.judgements["detector"] == detector]
        columns = ["window_id", "probability", "alarm_limit", "alarm"]
        return table.assign(fault=table["event"] > 0).merge(chosen[columns], on="window_id").reset_index(drop=True)

    def pressures(self, file: str) -> pd.DataFrame:
        """Return the main pressures of a recording in bar."""
        table = self._minutes[file]
        return table[["timestamp"]].assign(**{name: table[name].astype(float) / PASCAL_PER_BAR for name in PRESSURES})

    def largest_change(self, well: str, file: str, end: pd.Timestamp) -> tuple[str, float] | None:
        """Return the pressure whose last hour differs most from the learned normal value, and by how much."""
        pressures = [sensor for sensor in SENSORS if sensor.startswith("P")]  # a share makes no sense for °C
        usual = self.usual.loc[well, pressures]
        change = ((self._last_hour(file, end)[pressures] - usual) / usual.abs()).replace([np.inf, -np.inf], np.nan).dropna()
        if change.empty:
            return None
        sensor = change.abs().idxmax()
        return sensor, float(change[sensor])

    def first_choice(self) -> tuple[str, str]:
        """Return the well and recording for the start: normal operation, then a fault, with enough windows."""
        table = self.windows[self.windows["scored"]].assign(fault=lambda rows: rows["event"] > 0)
        both = table.groupby(["well", "file"])["fault"].agg(["mean", "size"])
        both = both[both["mean"].between(0.3, 0.7)]
        return both["size"].idxmax() if len(both) else tuple(table[["well", "file"]].iloc[0])


class DashboardCharts(Visualizer):
    """The charts of the project, as wide as their card."""

    def _figure(self, title: str, x_label: str, y_label: str, **options):
        """Return an empty chart that fills the width of its card."""
        plot = super()._figure(title, x_label, y_label, **options)
        plot.sizing_mode = "stretch_width"
        return plot


class Dashboard(pn.viewable.Viewer):
    """Replay a recording window by window and show what the detector reports."""

    TITLE = "Oil Well Fault Detector"
    TICK_MS = 300

    running = param.Boolean(default=False, doc="Whether the replay is running.")
    restart = param.Event(doc="Replay the recording from its first window.")
    well = param.Selector(doc="The well that is shown.")
    recording = param.Selector(doc="The recording that is shown.")
    detector = param.Selector(default="Improved", objects=["First version", "Improved"])
    position = param.Integer(default=1, bounds=(1, 2), doc="Number of windows that are shown.")
    speed = param.Selector(default=1, objects={"30 minutes per step": 1, "2 hours per step": 4, "6 hours per step": 12})

    def __init__(self, data: DashboardData, **params):
        """Build the page once. The replay only changes the content of its elements."""
        super().__init__(**params)
        self.data = data
        self.charts = DashboardCharts()
        self._callback = pn.state.add_periodic_callback(self._tick, period=self.TICK_MS, start=False)
        self._build()
        well, file = data.first_choice()
        wells = sorted(data.windows.loc[data.windows["scored"], "well"].unique())
        self.param.well.objects = {f"Well {name[-2:]}": name for name in wells}
        self._next_file = file
        self.well = well

    # Replay

    @param.depends("well", watch=True)
    def _open_well(self) -> None:
        """List the recordings of a well and open one of them."""
        self.running = False
        table = self.data.recordings(self.well)
        names = {f"{row.start:%d %b %Y, %H:%M}": row.file for row in table.itertuples()}  # no label here
        files = list(names.values())
        file = self._next_file if self._next_file in files else files[0]
        self._next_file = None
        self._well_info.param.update(title=f"Well {self.well[-2:]}", object=(
            f"{len(files)} recordings with scored windows. The detector was trained on other wells only and saw the "
            "first normal hours of this well."))
        self._recordings.value = pd.DataFrame({
            "start": table["start"].dt.strftime("%Y-%m-%d %H:%M"), "event": table["event"].map(EVENTS),
            "windows": table["windows"], "days": table["days"].round(1)})
        with param.parameterized.batch_call_watchers(self):
            self.param.recording.objects = names
            self.recording = file

    @param.depends("recording", "detector", watch=True)
    def _open_recording(self) -> None:
        """Draw a recording completely while paused, or from its beginning during the replay."""
        self._table = self.data.recording(self.recording, self.detector)
        self._pressures = self.data.pressures(self.recording)
        self._plot = self.charts.judgement_timeline(
            self._table, f"Well {self.well[-2:]}: fault probability of the last hour")
        available = {name: f"{label} ({name})" for name, label in PRESSURES.items()
                     if self._pressures[name].notna().any()}
        self._sensor_plot = self.charts.sensor_timeline(
            self._pressures, available or {"P-TPT": "No pressure recorded"},
            "Available main pressures", x_range=self._plot.x_range)
        self._plot.x_range.start = self._pressures["timestamp"].iloc[0]
        self._plot.x_range.end = self._pressures["timestamp"].iloc[-1]
        self.param.position.bounds = (1, max(2, len(self._table)))
        wanted = 1 if self.running else len(self._table)
        if self.position == wanted:
            self._refresh()
        else:
            self.position = wanted
        self._plot_pane.object, self._sensor_pane.object = self._plot, self._sensor_plot

    @param.depends("restart", watch=True)
    def _restart(self) -> None:
        """Start the replay at the first window."""
        self.position = 1
        self.running = True

    @param.depends("running", watch=True)
    def _toggle(self) -> None:
        """Start or pause the clock. A finished replay starts again."""
        if self.running and self.position >= len(self._table):
            self.position = 1
        self._callback.running = self.running

    def _tick(self) -> None:
        """Move the replay forward."""
        with pn.io.hold():
            if self.position < len(self._table):
                self.position = min(self.position + self.speed, len(self._table))
            else:
                self.running = False

    # Content

    @param.depends("position", watch=True)
    def _refresh(self) -> None:
        """Show everything that is known at the current moment of the replay."""
        shown = self._table.iloc[:self.position]
        now, finished = shown.iloc[-1], self.position >= len(self._table)
        alarms = shown[shown["alarm"]]
        self._plot.select_one({"name": "judgements"}).data = {
            name: shown[name] for name in ("end", "probability", "alarm_limit")}
        self._plot.select_one({"name": "alarms"}).data = {name: alarms[name] for name in ("end", "probability")}
        until = self._pressures[self._pressures["timestamp"] <= now["end"]] if not finished else self._pressures
        self._sensor_plot.select_one({"name": "sensors"}).data = until.to_dict("series")
        for box in self._plot.select(BoxAnnotation):
            box.visible = finished
        self._update_tiles(now, finished)
        before = self._table["alarm"].iloc[self.position - 2] if self.position > 1 else False
        if self.running and now["alarm"] and not before and pn.state.notifications:
            pn.state.notifications.warning(f"Alarm at {now['end']:%d %b %H:%M}", duration=3000)

    def _update_tiles(self, now: pd.Series, finished: bool) -> None:
        """Update the status, the four tiles and the summary."""
        alarm, days = bool(now["alarm"]), now["days"]
        self._status.param.update(label="Alarm" if alarm else "No alarm",
                                  icon="warning" if alarm else "check_circle",
                                  color="warning" if alarm else "success")
        change = self.data.largest_change(self.well, self.recording, now["end"])
        old = days > RELEARN_DAYS
        age = "Learning period" if days <= 0 else f"{days:.0f} days" if days >= 2 else f"{days * 24:.0f} hours"
        contents = {
            "probability": (f"{now['probability']:.2f} (limit {now['alarm_limit']:.2f})", alarm),
            "change": ("No value" if change is None else f"{change[0]}: {change[1]:+.0%}", False),
            "age": (age + (", may be out of date" if old else ""), old),
            "label": (EVENTS[now["event"]] if finished or not self.running else "Hidden during the replay", False)}
        for name, (text, warn) in contents.items():
            self._tiles[name].param.update(object=text, severity="warning" if warn else "info",
                                           variant="filled" if warn else "outlined")
        self._summary.object = self._summary_text(change) if finished else "The summary follows at the end of the recording."

    def _summary_text(self, change: tuple[str, float] | None) -> str:
        """Describe how well the detector did on the whole recording."""
        scored = self._table[self._table["scored"]]
        normal, fault = scored[~scored["fault"]], scored[scored["fault"]]
        parts = []
        if len(normal):
            parts.append(f"**Normal windows with a false alarm:** {normal['alarm'].sum()} of {len(normal)}")
        if len(fault):
            parts.append(f"**Fault windows found:** {fault['alarm'].sum()} of {len(fault)}")
        if change:
            parts.append(f"**Largest pressure change at the end:** {SENSOR_NAMES[change[0]]}, compared with the learning period. "
                         "This describes the data and does not explain the alarm.")
        return "\n\n".join(parts) + ("\n\nRed background: fault according to the dataset. "
                                     "Grey background: learning period.")

    # Layout

    def _build(self) -> None:
        """Create all elements of the page."""
        self._status = pn.ui.Chip(label="", size="small", margin=(0, 10))
        titles = {"probability": "Fault probability", "change": "Largest pressure change",
                  "age": "Time since learning", "label": "Label in the dataset"}
        self._tiles = {name: pn.ui.Alert("", title=title, margin=0, min_height=88) for name, title in titles.items()}
        self._well_info = pn.ui.Alert("", severity="info", margin=(0, 10))
        self._plot_pane, self._sensor_pane = pn.ui.Bokeh(height=300), pn.ui.Bokeh(height=260)
        self._summary = pn.ui.Markdown("", margin=(0, 16))
        self._recordings = pn.ui.Tabulator(
            pd.DataFrame(), show_index=False, height=300, layout="fit_columns", disabled=True, selectable=False,
            titles={"start": "First scored window", "event": "Event", "windows": "Scored windows",
                    "days": "Days since learning"})
        self._page = pn.ui.Page(
            title=self.TITLE,
            header=[pn.ui.Chip(label="3W dataset · recorded data", icon="memory", variant="outlined", size="small",
                               margin=(0, 10), sx={"color": "inherit", "borderColor": "rgba(255,255,255,0.5)"}),
                    self._status],
            sidebar=[self._sidebar()], main=[self._main()], main_width={"xs": "100%", "xl": 1680},
            theme_toggle=False,
            theme_config={"palette": {"primary": {"main": "#1f5fae"}, "background": {"default": "#f6f7fb"}},
                          "shape": {"borderRadius": 10}})

    @staticmethod
    def _card(*content):
        """Return a white card."""
        return pn.ui.Paper(*content, sx={"p": 1.5, "height": "100%"}, margin=0)

    @staticmethod
    def _grid(elements, **size):
        """Arrange elements in a grid that adapts to the width of the window."""
        return pn.ui.Grid(*(pn.ui.Grid(element, size=size) for element in elements), container=True, spacing=2)

    def _sidebar(self):
        """Return the controls of the replay."""
        running = self.param.running.rx
        return pn.ui.Column(
            pn.ui.Row(
                pn.ui.Toggle.from_param(self.param.running, label=running.where("Pause", "Play"), description="",
                                        icon=running.where("pause", "play_arrow"), color="primary"),
                pn.ui.Button.from_param(self.param.restart, label="Restart", description="",
                                        icon="restart_alt", variant="outlined")),
            pn.ui.Divider(margin=10),
            pn.ui.Select.from_param(self.param.well, label="Well", description=""),
            pn.ui.Select.from_param(self.param.recording, label="Recording", description=""),
            pn.ui.RadioBoxGroup.from_param(self.param.detector, label="Detector"),
            self._well_info,
            pn.ui.Divider(margin=10),
            pn.ui.IntSlider.from_param(self.param.position, label="Window", description=""),
            pn.ui.Select.from_param(self.param.speed, label="Speed", description=""))

    def _key_figures(self) -> list:
        """Return the three main results on new wells."""
        results = self.data.tables["results"]
        mean = results[results["test"].str.startswith("New")].groupby("detector").mean(numeric_only=True)
        cards = []
        for label, column, form in (("Score on new wells", "score", "{value:.2f}"),
                                    ("False alarms on normal windows", "false_alarms", "{value:.0%}"),
                                    ("Fault windows missed", "missed_faults", "{value:.0%}")):
            first, improved = mean.loc["First version", column], mean.loc["Improved", column]
            number = pn.ui.Number(value=improved, label=label, format=form, font_size="34pt", title_size="11pt",
                                  default_color=Visualizer.INK, height=110)
            note = pn.ui.Typography(f"First version: {form.format(value=first)}", variant="caption",
                                    sx={"color": "text.secondary"})
            cards.append(pn.ui.Column(number, note))
        return cards

    def _main(self):
        """Return the main area: tiles, timelines, key figures, charts and tables."""
        tables = self.data.tables
        plots = [self.charts.scores_by_test(tables["results"]), self.charts.found_by_event(tables["found_by_event"]),
                 self.charts.false_alarms_by_age(tables["false_alarms_by_age"]),
                 self.charts.false_alarms_by_well(tables["by_well"])]
        for plot in plots:
            plot.height = 360
        tabs = pn.ui.Tabs(("Recordings of this well", pn.ui.Column(self._recordings)),
                          ("About", pn.ui.Markdown(self._about_text(), margin=(10, 16))), margin=0)
        return pn.ui.Column(
            self._grid(self._tiles.values(), xs=12, sm=6, lg=3),
            self._card(self._plot_pane, self._sensor_pane, self._summary),
            self._grid([self._card(element) for element in self._key_figures()], xs=12, sm=4),
            self._grid([self._card(pn.ui.Bokeh(plot, height=360)) for plot in plots], xs=12, lg=6),
            self._card(tabs), styles={"gap": "16px"}, margin=(10, 0))

    def _about_text(self) -> str:
        """Return a short explanation of the page."""
        return ("This page replays recorded data. It is not connected to a well. Every window covers one hour, and a "
                "new window follows every 30 minutes. The probability of each window comes from a detector that was "
                "trained without the well that is shown.\n\n"
                "The score is the mean of two shares: normal windows without an alarm and fault windows found. Every "
                "well and every fault type counts as described in the README.\n\n"
                "Data: 3W dataset 2.0.0 by Petrobras (https://github.com/petrobras/3W, CC BY 4.0), reduced to one "
                "value per minute.")

    def __panel__(self):
        """Return the page to Panel."""
        return self._page


def main() -> int:
    """Load the data, start the local server and open the dashboard in the browser."""
    parser = argparse.ArgumentParser(description="Show recordings and results in the browser.")
    parser.add_argument("--port", type=int, default=5006, help="port of the local server")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    arguments = parser.parse_args()
    print("Reading the recordings and results ...")
    try:
        data = DashboardData.load()
    except (WellMonitorError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    try:
        # A function is passed so that every browser tab receives its own dashboard.
        server = pn.serve({"/": lambda: Dashboard(data)}, port=arguments.port, address="localhost",
                          title=Dashboard.TITLE, show=not arguments.no_browser, start=False, verbose=False)
    except OSError:
        print(f"Error: port {arguments.port} is in use. Try: python dashboard.py --port "
              f"{arguments.port + 1}", file=sys.stderr)
        return 1
    server.start()
    print(f"Dashboard: http://localhost:{arguments.port}/  (stop with Ctrl+C)")
    try:
        server.io_loop.start()
    except KeyboardInterrupt:
        print("Dashboard stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
