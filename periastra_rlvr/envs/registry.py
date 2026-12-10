"""Registry of all parametrically infinite Periastra RLVR physics environments."""

from __future__ import annotations

from typing import Dict, List

from ..core import BasePhysicsEnv
from .asymptotic_rg import AsymptoticRGLawEnv
from .battery_ecm_thermal import BatteryECMThermalEnv
from .bayesian_uq import BayesianFaultUQEnv
from .cht_fvm import CHTFiniteVolumeEnv
from .datacenter_hbm import DatacenterHBMStackEnv
from .mac_divfree import MACDivFreeProjectorEnv
from .orbital_kepler import OrbitalKeplerEnv
from .symplectic_orbit import SymplecticHamiltonianEnv
from .thermal_runaway import ThermalRunawayWallEnv

_ENV_CLASSES = [
    DatacenterHBMStackEnv,
    BatteryECMThermalEnv,
    OrbitalKeplerEnv,
    CHTFiniteVolumeEnv,
    MACDivFreeProjectorEnv,
    ThermalRunawayWallEnv,
    SymplecticHamiltonianEnv,
    BayesianFaultUQEnv,
    AsymptoticRGLawEnv,
]

ENV_REGISTRY: Dict[str, BasePhysicsEnv] = {cls.env_id: cls() for cls in _ENV_CLASSES}


def list_env_ids() -> List[str]:
    """Return ordered list of registered environment ID strings."""
    return list(ENV_REGISTRY.keys())


def list_envs() -> List[Dict[str, str]]:
    return [
        {
            "env_id": env.env_id,
            "title": env.title,
            "domain": env.domain,
            "func_name": env.func_name,
        }
        for env in ENV_REGISTRY.values()
    ]


def get_env(env_id: str) -> BasePhysicsEnv:
    if env_id not in ENV_REGISTRY:
        valid = ", ".join(sorted(ENV_REGISTRY.keys()))
        raise KeyError(f"Unknown env_id '{env_id}'. Valid environments: {valid}")
    return ENV_REGISTRY[env_id]
