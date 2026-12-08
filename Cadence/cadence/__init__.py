"""Cadence: Inverse timbral and spectral identifiability under room-acoustic misspecification."""
from __future__ import annotations

from .acoustic_sim import (
    DEFAULT_SEED,
    RoomTimbreBatch,
    erb_filterbank_matrix,
    generate_room_timbre_batch,
    harmonic_source_envelope_db,
    room_transfer_gain_db,
)
from .spectral_wall import (
    SpectralWallMetrics,
    compute_erb_crlb,
    evaluate_direct_harmonic_regime,
    evaluate_spectral_wall_regime,
    run_cadence_benchmark,
    run_cadence_cp2_sweep,
)

__all__ = [
    "DEFAULT_SEED",
    "RoomTimbreBatch",
    "SpectralWallMetrics",
    "compute_erb_crlb",
    "erb_filterbank_matrix",
    "evaluate_direct_harmonic_regime",
    "evaluate_spectral_wall_regime",
    "generate_room_timbre_batch",
    "harmonic_source_envelope_db",
    "room_transfer_gain_db",
    "run_cadence_benchmark",
    "run_cadence_cp2_sweep",
]
