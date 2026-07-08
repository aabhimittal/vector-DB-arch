"""Nemotron/diffusion-style parallel generation prototype (simulated)."""

from .diffusion import AutoregressiveGenerator, DiffusionGenerator
from .generator import GenerationResult, Generator, SimulatedWork
from .pipeline import ParallelPipeline, PipelineReport, Request

__all__ = [
    "Generator",
    "GenerationResult",
    "SimulatedWork",
    "AutoregressiveGenerator",
    "DiffusionGenerator",
    "ParallelPipeline",
    "PipelineReport",
    "Request",
]
