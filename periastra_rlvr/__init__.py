"""Periastra RLVR — Anti-Reward-Hacking Physics & Scientific-Coding Verification Engine."""

from .adapters.prime_verifiers import PeriastraVerifiersEnv, RubricScore
from .adapters.trl import build_grpo_dataset, make_grpo_reward_func
from .core import BasePhysicsEnv, GateBreakdown, GradeResult, RLVRTask
from .envs.registry import ENV_REGISTRY, get_env, list_env_ids, list_envs
from .hackbench import run_hackbench
from .receipts import sign_grade_receipt, verify_grade_receipt
from .sandbox import ASTAuditResult, IsolatedWorkerPool, audit_ast, execute_calls, extract_answer_code

__version__ = "0.4.0"

__all__ = [
    "__version__",
    "ASTAuditResult",
    "BasePhysicsEnv",
    "ENV_REGISTRY",
    "GateBreakdown",
    "GradeResult",
    "IsolatedWorkerPool",
    "PeriastraVerifiersEnv",
    "RLVRTask",
    "RubricScore",
    "audit_ast",
    "build_grpo_dataset",
    "execute_calls",
    "extract_answer_code",
    "get_env",
    "list_env_ids",
    "list_envs",
    "make_grpo_reward_func",
    "run_hackbench",
    "sign_grade_receipt",
    "verify_grade_receipt",
]
