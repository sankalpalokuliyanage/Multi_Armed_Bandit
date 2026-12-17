"""Live three-arm bandit dashboard. Run with python simulator.py."""

import sys

import numpy as np
from PySide6 import QtCore, QtWidgets as W
import pyqtgraph as pg

from agents import EpsilonGreedyAgent, GreedyAgent, RandomAgent
from bandit import MultiArmedBandit
from experiments.epsilon_decay import schedules
from simulation import PROBABILITIES, PULLS

MODES = ("Random", "Greedy", "Epsilon-greedy", "Linear decay", "Exponential decay")
COLORS = ("#6750c2", "#008375", "#c45619")
SPEEDS = (1, 5, 10, 50, 100, 500, 1000, 5000)


class Session:
    def __init__(self, mode, epsilon):
        self.env = MultiArmedBandit(PROBABILITIES)
        self.agent = {"Random": RandomAgent, "Greedy": GreedyAgent}.get(
            mode, EpsilonGreedyAgent)(self.env.num_arms)
        self.curve = None
        if mode.endswith("decay"):
            self.curve = schedules(PULLS)[mode.split()[0]]
            self.agent.epsilon = float(self.curve[0])
        elif mode == "Epsilon-greedy":
            self.agent.epsilon = epsilon
        self.n = self.wins = self.optimal = 0
        self.regret = 0.0
        self.last = None
        self.history = np.empty((PULLS, 4))

    def pull(self):
        if self.n >= PULLS:
            return
        agent = self.agent
        if self.curve is not None:
            agent.epsilon = float(self.curve[self.n])
        action = agent.select_action()
        reward = self.env.pull(action)
        agent.update(action, reward)
        self.last = action, reward
        self.n += 1
        self.wins += reward
        self.optimal += PROBABILITIES[action] == max(PROBABILITIES)
        self.regret += max(PROBABILITIES) - PROBABILITIES[action]
        self.history[self.n - 1] = (*agent.q_values, self.wins / self.n)


def label(text="", size=10, color="#53677d", bold=False):
    widget = W.QLabel(text)
    weight = 650 if bold else 400
    widget.setStyleSheet(f"color:{color};font-size:{size}pt;font-weight:{weight}")
    return widget


def row(parent):
    layout = W.QHBoxLayout()
    layout.setSpacing(12)
    parent.addLayout(layout)
    return layout


def panel(layout):
    box = W.QFrame()
    box.setObjectName("panel")
    layout.addWidget(box, 1)
    inside = W.QVBoxLayout(box)
    inside.setContentsMargins(16, 12, 16, 12)
    return inside


def graph(title, unit):
    plot = pg.PlotWidget(background="white")
    plot.setMinimumSize(250, 150)
    plot.setTitle(title, color="#162d46", size="11pt")
    plot.setLabel("bottom", "Pulls")
    plot.setLabel("left", unit)
    plot.showGrid(y=True, alpha=.18)
    plot.setMouseEnabled(x=False, y=False)
    plot.setMenuEnabled(False)
    plot.hideButtons()
    plot.setYRange(0, 1, padding=.02)
    return plot


class Simulator(W.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Bandit Lab  |  Interactive simulation")
        self.resize(1080, 710)
        self.setStyleSheet("""
            QWidget {font: 10pt "Segoe UI"; color:#18334b}
            Simulator {background:#eff4f8}
            QFrame#panel {background:white; border-radius:12px}
            QPushButton,QComboBox {border:1px solid #c5d3df; background:white;
                padding:7px 14px; border-radius:6px}
            QPushButton:hover {background:#e2f5f1}
            QPushButton:disabled {color:#95a7b8}
            QPushButton#start {background:#00776b;color:white;font-weight:bold}
            QPushButton#start:disabled {background:#90aaa9}
            QSlider::groove:horizontal {height:5px;background:#d6e2ed;border-radius:2px}
            QSlider::sub-page:horizontal {background:#008375}
            QSlider::handle:horizontal {width:14px;margin:-5px 0;background:#00776b;border-radius:7px}
            QSlider:disabled::handle:horizontal {background:#a2afbe}
        """)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        root = W.QVBoxLayout(self)
        root.setContentsMargins(22, 16, 22, 16)
        root.setSpacing(12)
        head = row(root)
        head.addWidget(label("Bandit Lab", 20, "#132b42", True))
        head.addWidget(label("Three arms   /   10,000 pulls"))
        head.addStretch()
        self.status = label("", 11, "#00776b", True)
        head.addWidget(self.status)

        controls = row(panel(row(root)))
        self.mode = W.QComboBox()
        self.mode.addItems(MODES)
        self.mode.setCurrentIndex(2)
        controls.addWidget(self.mode)
        self.eps_text = label()
        self.speed_text = label()
        self.eps = self.slider(controls, self.eps_text, 100, 10)
        self.speed = self.slider(controls, self.speed_text, len(SPEEDS)-1, 2)
        self.start = W.QPushButton("Start")
        self.start.setObjectName("start")
        self.step = W.QPushButton("Step")
        reset = W.QPushButton("Reset")
        for button, slot in [(self.start, self.toggle), (self.step, lambda: self.advance()), (reset, self.reset)]:
            controls.addWidget(button)
            button.clicked.connect(slot)

        cards = row(root)
        self.arms = []
        for name, probability, color in zip("ABC", PROBABILITIES, COLORS):
            card = panel(cards)
            top = row(card)
            top.addWidget(label(f"ARM {name}", 11, color, True))
            top.addStretch()
            top.addWidget(label(f"True odds  {probability:.0%}"))
            q = label("", 19, color, True)
            card.addWidget(q)
            bar = W.QProgressBar()
            bar.setTextVisible(False)
            bar.setFixedHeight(6)
            bar.setStyleSheet("QProgressBar {background:#edf1f6;border:0;} QProgressBar::chunk {background:"+color+";}")
            card.addWidget(bar)
            detail = label()
            card.addWidget(detail)
            self.arms.append((q, bar, detail))

        stats = row(panel(row(root)))
        self.metrics = []
        for key in ("Pulls", "Total wins", "Win rate", "Best arm %", "Regret"):
            stats.addWidget(label(key))
            value = label("", 12, "#112c49", True)
            stats.addWidget(value, 1)
            self.metrics.append(value)

        plots = row(root)
        self.qplot = graph("Estimated value by arm", "Q")
        self.rplot = graph("Running win rate", "Wins / pulls")
        for plot in (self.qplot, self.rplot):
            panel(plots).addWidget(plot)
        self.lines = []
        for color, p in zip(COLORS, PROBABILITIES):
            self.qplot.addLine(y=p, pen=pg.mkPen(color, style=QtCore.Qt.DashLine))
            self.lines.append(self.qplot.plot(pen=pg.mkPen(color, width=2)))
        self.rplot.addLine(y=max(PROBABILITIES), pen=pg.mkPen("#008375", style=QtCore.Qt.DashLine))
        self.lines.append(self.rplot.plot(pen=pg.mkPen("#205386", width=2)))
        root.addWidget(label("Dashed lines show true arm probabilities (left) and the best expected win rate (right).   •   Reset to change strategy.", 9))
        self.mode.currentIndexChanged.connect(self.reset)
        self.eps.valueChanged.connect(self.change_epsilon)
        self.speed.valueChanged.connect(self.change_speed)
        self.change_speed()
        self.reset()

    def slider(self, layout, caption, maximum, initial):
        slider = W.QSlider(QtCore.Qt.Horizontal)
        slider.setRange(0, maximum)
        slider.setValue(initial)
        layout.addWidget(caption)
        layout.addWidget(slider, 1)
        return slider

    def reset(self):
        self.timer.stop()
        self.mode.setEnabled(True)
        self.session = Session(self.mode.currentText(), self.eps.value()/100)
        self.eps.setVisible(self.mode.currentText() == "Epsilon-greedy")
        self.refresh()

    def change_epsilon(self):
        self.session.agent.epsilon = self.eps.value()/100
        self.refresh()

    def change_speed(self):
        speed = SPEEDS[self.speed.value()]
        self.speed_text.setText(f"{speed:,} pulls/s")
        self.batch = max(1, speed // 50)
        self.timer.setInterval(round(1000 * self.batch / speed))

    def toggle(self):
        if self.timer.isActive():
            self.timer.stop()
        else:
            self.timer.start()
        self.refresh()

    def tick(self):
        self.advance(self.batch)

    def advance(self, count=1):
        for _ in range(min(count, PULLS - self.session.n)):
            self.session.pull()
        self.refresh()

    def refresh(self):
        s = self.session
        agent = s.agent
        done = s.n == PULLS
        if done:
            self.timer.stop()
        running = self.timer.isActive()
        self.mode.setEnabled(not running and not s.n)
        self.step.setEnabled(not running and not done)
        self.start.setEnabled(not done)
        self.start.setText("Pause" if running else "Resume" if s.n and not done else "Start")
        state = "Complete" if done else "Running" if running else "Paused" if s.n else "Ready"
        self.status.setText(state)
        epsilon = getattr(agent, "epsilon", None)
        self.eps_text.setText("ε  —" if epsilon is None else f"ε  {epsilon:.3f}")
        for i, (q, bar, detail) in enumerate(self.arms):
            n = agent.counts[i]
            q.setText(f"Q  {agent.q_values[i]:.3f}" if n else "Q  —")
            bar.setValue(round(agent.q_values[i]*100))
            last = ""
            if s.last and s.last[0] == i:
                last = f"     •     Last reward  {s.last[1]}"
            detail.setText(f"{n:,} pulls{last}")
        for widget, text in zip(self.metrics, [f"{s.n:,}", f"{s.wins:,}",
                f"{s.wins/s.n:.1%}" if s.n else "—",
                f"{s.optimal/s.n:.1%}" if s.n else "—", f"{s.regret:,.1f}"]):
            widget.setText(text)
        for plot in (self.qplot, self.rplot):
            plot.setXRange(0, max(10, s.n), padding=0)
        x = np.arange(1, s.n+1)
        for i, line in enumerate(self.lines):
            line.setData(x, s.history[:s.n, i], symbol="o" if s.n == 1 else None)


if __name__ == "__main__":
    app = W.QApplication(sys.argv)
    window = Simulator()
    window.show()
    sys.exit(app.exec())
