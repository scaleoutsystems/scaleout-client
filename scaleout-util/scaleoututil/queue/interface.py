"""Contracts the PriorityQueue depends on.

Both are Protocols (structural typing): any class with the right shape satisfies them,
no inheritance required.
"""

from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable

from scaleoututil.queue.record import PriorityClass, QueueRecord, QueueStats, SendResult


@runtime_checkable
class TransportAdapter(Protocol):
    """Sends a single record over a concrete protocol.

    Implementations live next to their protocol (e.g. scaleoututil/grpc/grpc_transport.py).
    The adapter owns encoding/decoding, endpoint dispatch, and result translation.
    """

    def send(self, record: QueueRecord) -> SendResult:
        """Send one record and return the result."""

    def on_requeue(self, record_ids: list[str]) -> None:
        """Handle records the backend put back in the queue."""


@runtime_checkable
class PersistentBackend(Protocol):
    """Stores records and decides scheduling order (strict priority + per-class FIFO/LIFO).

    Class registration is dynamic — add/remove at runtime — and the backend always
    maintains an undeletable default class to absorb orphaned records.

    Backpressure (drop-oldest within class) and age-based decay (drop/demote) live
    here too, since both depend on backend-specific state tracking.
    """

    def append(self, record: QueueRecord) -> None:
        """Add a record to the queue of its priority class."""

    def next_record(self) -> Optional[QueueRecord]:
        """Return the next record to send, or None."""

    def mark_sent(self, record_id: str) -> None:
        """Mark a record as sent and waiting for its ack."""

    def mark_acked(self, record_id: str) -> None:
        """Remove a record whose ack arrived."""

    def mark_failed(self, record_id: str, retry: bool) -> None:
        """Remove a failed record, or put it back in the queue when retry is True."""

    def requeue_inflight(self) -> None:
        """Put every record that is not yet acked back in the queue."""

    def sweep_unacked(self) -> list[str]:
        """Requeue sent records whose ack is overdue, and return their ids."""

    def stats(self) -> dict[str, QueueStats]:
        """Return the queue statistics per priority class."""

    def add_class(self, cls: PriorityClass) -> None:
        """Register a new priority class."""

    def remove_class(self, name: str, force: bool = False) -> int:
        """Remove a priority class. Return the number of records moved to the default class."""

    def replace_class(self, cls: PriorityClass) -> None:
        """Replace the definition of an existing priority class."""
