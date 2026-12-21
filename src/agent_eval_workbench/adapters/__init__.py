"""Agent adapters normalizing framework-specific agents to StepRequest/StepResponse."""

from agent_eval_workbench.adapters.base import (
    AdapterError,
    AdapterHTTPError,
    AdapterProtocolError,
    AdapterTimeoutError,
    AgentAdapter,
    StepRequest,
    StepResponse,
)
from agent_eval_workbench.adapters.callable_adapter import CallableAgentAdapter
from agent_eval_workbench.adapters.langgraph_adapter import LangGraphAdapter
from agent_eval_workbench.adapters.openai_agents_adapter import OpenAIAgentsAdapter
from agent_eval_workbench.adapters.reference import ReferenceToolCallingAdapter
from agent_eval_workbench.adapters.subprocess_adapter import (
    DEFAULT_SUBPROCESS_ENV_ALLOWLIST,
    SubprocessEnvPolicy,
    SubprocessHttpAdapter,
    SubprocessStdioAdapter,
    is_sensitive_env_var,
    scrub_subprocess_env,
)

__all__ = [
    "AdapterError",
    "AdapterHTTPError",
    "AdapterProtocolError",
    "AdapterTimeoutError",
    "AgentAdapter",
    "CallableAgentAdapter",
    "DEFAULT_SUBPROCESS_ENV_ALLOWLIST",
    "LangGraphAdapter",
    "OpenAIAgentsAdapter",
    "ReferenceToolCallingAdapter",
    "StepRequest",
    "StepResponse",
    "SubprocessEnvPolicy",
    "SubprocessHttpAdapter",
    "SubprocessStdioAdapter",
    "is_sensitive_env_var",
    "scrub_subprocess_env",
]
