"""A small rclpy client for the twin's services: one node with a background executor, blocking calls."""

from __future__ import annotations

import threading
import time

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter

from voa_core.experiments.backend import BackendExecutionError


class Ros:
    """One rclpy node with a background executor; blocking service calls."""

    def __init__(self, name: str = "voa_gazebo_backend"):
        if not rclpy.ok():
            rclpy.init()
        # wall clock: the backend only calls services, and a sim-time node would process every /clock message
        self.node = Node(name, parameter_overrides=[Parameter("use_sim_time", value=False)])
        self.ex = MultiThreadedExecutor(num_threads=4)
        self.ex.add_node(self.node)
        threading.Thread(target=self.ex.spin, daemon=True).start()
        self.clients = {}

    def call(self, srv, name: str, req, timeout: float = 600.0):
        if name not in self.clients:
            self.clients[name] = self.node.create_client(srv, name)
        cli = self.clients[name]
        if not cli.wait_for_service(timeout_sec=60.0):
            raise BackendExecutionError(f"{name} not available")
        fut = cli.call_async(req)
        end = time.monotonic() + timeout
        while not fut.done() and time.monotonic() < end:
            time.sleep(0.01)
        if not fut.done():
            raise BackendExecutionError(f"{name} timed out after {timeout:.0f} s")
        return fut.result()

    def shutdown(self):
        self.ex.shutdown()
        self.node.destroy_node()
        rclpy.shutdown()
