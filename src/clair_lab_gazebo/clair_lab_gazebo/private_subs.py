"""Short-lived subscriptions in a private ROS context.

Creating and destroying a subscription on a node that a multi-threaded executor spins races with the executor in
Humble ('cannot use Destroyable because destruction was requested', the executor then dies). The twin needs
subscriptions that exist only for a moment: the lazy camera bridge renders the RGB-D sensor only while someone
subscribes, and /joint_states at 500 Hz of simulation time costs a large share of a core in a Python node when it is
always subscribed. `PrivateSubs` opens its own context, node and executor, spins them in its own thread, and shuts
the whole context down on exit, so the long-lived node and its executor are never touched.
"""

from __future__ import annotations

import threading

import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node


class PrivateSubs:
    """with PrivateSubs("name", [(topic, msg_type, callback), ...]): the callbacks run in a private thread."""

    def __init__(self, name: str, subs):
        self.name, self.subs = name, list(subs)
        self._stop = threading.Event()

    def __enter__(self) -> "PrivateSubs":
        self.ctx = Context()
        rclpy.init(context=self.ctx)
        self.node = Node(self.name, context=self.ctx)
        for topic, typ, cb in self.subs:
            self.node.create_subscription(typ, topic, cb, 10)
        self.ex = SingleThreadedExecutor(context=self.ctx)
        self.ex.add_node(self.node)
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()
        return self

    def _spin(self) -> None:
        while not self._stop.is_set():
            self.ex.spin_once(timeout_sec=0.05)

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self.thread.join()
        self.ex.shutdown()
        self.node.destroy_node()
        rclpy.shutdown(context=self.ctx)
