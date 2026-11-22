"""
In-Memory Mock MQTT Broker with QoS 1, Wildcard Matching, and Resilience Testing Controls.
Provides deterministic, hermetic local testing without requiring an external Mosquitto daemon.
Supports packet drop injection, duplicate delivery simulation, and disconnect/reconnect testing.
"""

import fnmatch
import random
import re
import threading
from typing import Dict, List, Callable, Optional, Set, Tuple, Any


def topic_matches(subscription_pattern: str, published_topic: str) -> bool:
    """
    Evaluates whether a published topic matches an MQTT subscription pattern.
    Supports MQTT standard wildcards:
    - '+' matches exactly one topic level
    - '#' matches zero or more topic levels at the end of the pattern
    """
    sub_parts = subscription_pattern.split("/")
    pub_parts = published_topic.split("/")

    sub_len = len(sub_parts)
    pub_len = len(pub_parts)

    i = 0
    j = 0
    while i < sub_len and j < pub_len:
        if sub_parts[i] == "#":
            # '#' at the end matches everything remaining
            return True
        elif sub_parts[i] == "+":
            # '+' matches single segment
            i += 1
            j += 1
        elif sub_parts[i] == pub_parts[j]:
            i += 1
            j += 1
        else:
            return False

    if i < sub_len and sub_parts[i] == "#":
        return True

    return i == sub_len and j == pub_len


class MockMQTTBroker:
    """
    In-memory MQTT broker engine for unit and integration testing.
    Thread-safe and supports QoS 0 and QoS 1 pub/sub mechanics.
    """

    def __init__(self, name: str = "MockBroker"):
        self.name = name
        self._lock = threading.RLock()
        # client_id -> {"on_message": callback, "on_publish": callback, "connected": bool}
        self._clients: Dict[str, Dict[str, Any]] = {}
        # client_id -> set of subscription topic patterns
        self._subscriptions: Dict[str, Set[Tuple[str, int]]] = {}
        # Monotonic message ID counter
        self._mid_counter = 1

        # Chaos / Resilience experimental simulation controls
        self.packet_drop_rate: float = 0.0
        self.duplicate_rate: float = 0.0
        self._total_published: int = 0
        self._total_dropped: int = 0
        self._total_duplicates_generated: int = 0

    def register_client(
        self,
        client_id: str,
        on_message: Optional[Callable[[str, bytes, int], None]] = None,
        on_publish: Optional[Callable[[int], None]] = None
    ) -> None:
        """Connects a new client to the broker."""
        with self._lock:
            self._clients[client_id] = {
                "on_message": on_message,
                "on_publish": on_publish,
                "connected": True
            }
            if client_id not in self._subscriptions:
                self._subscriptions[client_id] = set()

    def disconnect_client(self, client_id: str) -> None:
        """Simulates network disconnect for a client."""
        with self._lock:
            if client_id in self._clients:
                self._clients[client_id]["connected"] = False

    def reconnect_client(self, client_id: str) -> None:
        """Restores network connection for a client."""
        with self._lock:
            if client_id in self._clients:
                self._clients[client_id]["connected"] = True

    def is_connected(self, client_id: str) -> bool:
        with self._lock:
            return bool(self._clients.get(client_id, {}).get("connected", False))

    def subscribe(self, client_id: str, topic_pattern: str, qos: int = 1) -> None:
        """Registers a topic subscription for a client."""
        with self._lock:
            if client_id not in self._subscriptions:
                self._subscriptions[client_id] = set()
            self._subscriptions[client_id].add((topic_pattern, qos))

    def unsubscribe(self, client_id: str, topic_pattern: str) -> None:
        with self._lock:
            if client_id in self._subscriptions:
                self._subscriptions[client_id] = {
                    (t, q) for (t, q) in self._subscriptions[client_id] if t != topic_pattern
                }

    def publish(
        self,
        publisher_id: str,
        topic: str,
        payload: bytes,
        qos: int = 1
    ) -> Tuple[int, bool]:
        """
        Publishes a message to all matching connected subscribers.
        Returns: (message_id, is_delivered)
        """
        with self._lock:
            self._total_published += 1
            mid = self._mid_counter
            self._mid_counter += 1

            # Check if publisher is currently connected
            if not self._clients.get(publisher_id, {}).get("connected", False):
                return mid, False

            # Experimental simulated packet drop
            if self.packet_drop_rate > 0.0 and random.random() < self.packet_drop_rate:
                self._total_dropped += 1
                # Packet dropped in flight; no delivery and no PUBACK
                return mid, False

            # Deliver to all matching subscribers
            delivered_to_any = False
            for cid, subs in self._subscriptions.items():
                c_info = self._clients.get(cid, {})
                if not c_info.get("connected", False):
                    continue

                for sub_pattern, sub_qos in subs:
                    if topic_matches(sub_pattern, topic):
                        cb = c_info.get("on_message")
                        if cb:
                            cb(topic, payload, min(qos, sub_qos))
                            delivered_to_any = True

                            # Experimental simulated duplicate delivery
                            if self.duplicate_rate > 0.0 and random.random() < self.duplicate_rate:
                                self._total_duplicates_generated += 1
                                cb(topic, payload, min(qos, sub_qos))
                        break

            # Trigger QoS 1 PUBACK callback on publisher
            if qos >= 1:
                pub_cb = self._clients.get(publisher_id, {}).get("on_publish")
                if pub_cb:
                    pub_cb(mid)

            return mid, True

    def get_stats(self) -> Dict[str, Any]:
        """Returns diagnostic statistics of broker activity."""
        with self._lock:
            return {
                "total_published": self._total_published,
                "total_dropped": self._total_dropped,
                "total_duplicates_generated": self._total_duplicates_generated,
                "active_clients": sum(1 for c in self._clients.values() if c["connected"]),
                "total_subscriptions": sum(len(s) for s in self._subscriptions.values())
            }

    def clear(self) -> None:
        """Resets broker state."""
        with self._lock:
            self._clients.clear()
            self._subscriptions.clear()
            self._mid_counter = 1
            self.packet_drop_rate = 0.0
            self.duplicate_rate = 0.0
            self._total_published = 0
            self._total_dropped = 0
            self._total_duplicates_generated = 0
