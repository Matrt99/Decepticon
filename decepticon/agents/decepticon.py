"""Decepticon — autonomous red team coordinator agent.

Engagement-ready agent that builds the OPPLAN from existing RoE/CONOPS
documents and executes the kill chain by delegating to specialist sub-agents.
The launcher selects this assistant when the operator picks an existing
engagement; for fresh engagements it picks the standalone soundwave assistant
instead, which writes the planning documents this agent then consumes.

Uses create_agent() directly (not create_deep_agent()) to control the
middleware stack precisely.

Middleware stack (selected for orchestration):
  1. EngagementContextMiddleware — inject engagement metadata (slug, target, RoE)
  2. SkillsMiddleware — progressive disclosure of SKILL.md knowledge
  3. FilesystemMiddleware — file ops for reading/updating engagement docs
  4. SubAgentMiddleware — task() tool for delegating to sub-agents
  5. OPPLANMiddleware — OPPLAN CRUD tools (create/add/get/list/update objectives)
  6. ModelFallbackMiddleware — primary → fallback on provider failure (chain from Credentials inventory)
  7. SummarizationMiddleware — auto-compact for long orchestration sessions
  8. AnthropicPromptCachingMiddleware — cache system prompt for Anthropic models
  9. PatchToolCallsMiddleware — repair dangling tool calls

The orchestrator has tools=[] — all offensive work goes through task()
delegation to specialist sub-agents. SandboxNotificationMiddleware lives
on each sub-agent (where bash actually runs), not here.

OPPLAN replaces TodoListMiddleware with domain-specific objective tracking:
  - 5 CRUD tools following Claude Code's V2 Task tool patterns
  - Dynamic state injection: every LLM call sees OPPLAN progress table
  - State transition validation with dependency checking

Sub-agents are passed as CompiledSubAgent, wrapping existing agent factories
(create_recon_agent, create_exploit_agent, create_postexploit_agent, and the
specialist analyst/reverser/contract_auditor/cloud_hunter/ad_operator agents)
so they run with their full middleware stack and skill sets intact. Soundwave
is intentionally NOT a sub-agent here: the launcher routes to its standalone
assistant when document generation is needed.
"""

import logging
import os
import sys
from pathlib import Path

from deepagents.middleware.patch_tool_calls import PatchToolCallsMiddleware
from deepagents.middleware.subagents import CompiledSubAgent, SubAgentMiddleware
from deepagents.middleware.summarization import create_summarization_middleware
from langchain.agents import create_agent
from langchain.agents.middleware import ModelFallbackMiddleware
from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware

from decepticon.agents.prompts import load_prompt
from decepticon.backends import DockerSandbox
from decepticon.core.config import load_config
from decepticon.core.subagent_streaming import StreamingRunnable
from decepticon.llm import LLMFactory
from decepticon.middleware import (
    EngagementContextMiddleware,
    FilesystemMiddleware,
    OPPLANMiddleware,
    SkillsMiddleware,
)


# ============================================================================
# Phase 4 hardening (Matheus's fork, branch phase4-hardening).
# See decepticon-config/notes/runtime-decisions.md and security-review.md.
# ============================================================================
_PHASE4_LOG = logging.getLogger(__name__)


def _resolve_phase4_config() -> Path | None:
    """Sentinel walk: find first ancestor containing both .planning/ and
    decepticon-config/. Survives upstream restructures that would shift a
    hard-coded parents[N] off-target."""
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        candidate = parent / "decepticon-config"
        if candidate.is_dir() and (parent / ".planning").is_dir():
            return candidate
    return None


_PHASE4_CONFIG = _resolve_phase4_config()
if _PHASE4_CONFIG and str(_PHASE4_CONFIG.parent) not in sys.path:
    # We insert the PARENT (Agente_RedTeam/) so the hyphenated `decepticon-config/`
    # is reachable via the `decepticon_config.middleware` namespace shim that
    # decepticon-config/tests/conftest.py installs. Direct production loading
    # uses a sys.modules alias (set below) for the same effect outside tests.
    sys.path.insert(0, str(_PHASE4_CONFIG.parent))

try:
    if _PHASE4_CONFIG is not None:
        # Production loading path: install the decepticon_config.middleware
        # namespace mapping in sys.modules so the hyphenated directory works.
        import importlib.util
        import types as _types

        if "decepticon_config" not in sys.modules:
            _pkg = _types.ModuleType("decepticon_config")
            _pkg.__path__ = [str(_PHASE4_CONFIG)]
            sys.modules["decepticon_config"] = _pkg

        _mw_dir = _PHASE4_CONFIG / "middleware"
        if "decepticon_config.middleware" not in sys.modules and _mw_dir.is_dir():
            _init = _mw_dir / "__init__.py"
            if _init.is_file():
                _spec = importlib.util.spec_from_file_location(
                    "decepticon_config.middleware",
                    str(_init),
                    submodule_search_locations=[str(_mw_dir)],
                )
                _mod = importlib.util.module_from_spec(_spec)
                sys.modules["decepticon_config.middleware"] = _mod
                _spec.loader.exec_module(_mod)

    from decepticon_config.middleware.disabled_agents import (  # noqa: E402
        filter_subagents as _filter_subagents,
    )
    from decepticon_config.middleware.disabled_agents import (  # noqa: E402
        parse_disabled_agents as _parse_disabled_agents,
    )
    from decepticon_config.middleware.plan_only_mode import PlanOnlyModeMiddleware  # noqa: E402
    from decepticon_config.middleware.tier_killswitch import TierKillSwitchMiddleware  # noqa: E402

    _PHASE4_HARDENING = True
    _PHASE4_LOG.info("Phase 4 hardening loaded from %s", _PHASE4_CONFIG)
except ImportError as exc:
    _PHASE4_HARDENING = False
    _PHASE4_LOG.warning(
        "Phase 4 hardening NOT loaded (decepticon-config import failed: %s). "
        "Continuing without TierKillSwitch/PlanOnly middleware.",
        exc,
    )

    # Fallback no-ops so the rest of this module keeps loading.
    def _parse_disabled_agents(_env_value):
        return set()

    def _filter_subagents(subagents, _disabled):
        return subagents


def create_decepticon_agent():
    """Initialize the Decepticon Orchestrator using create_agent() directly.

    Context engineering decisions:
      - Explicit middleware stack instead of create_deep_agent() defaults
      - SubAgentMiddleware: task() tool for delegating to specialist sub-agents
      - OPPLANMiddleware: 5 CRUD tools for objective tracking (Claude Code V2 Task pattern)
      - ModelFallbackMiddleware: primary → fallback chain built from the user's Credentials inventory
    Returns a compiled LangGraph agent ready for invocation.
    """
    config = load_config()

    factory = LLMFactory()
    llm = factory.get_model("decepticon")
    fallback_models = factory.get_fallback_models("decepticon")

    # DockerSandbox here only backs FilesystemMiddleware (read/write
    # engagement docs). The orchestrator has tools=[], so the bash module's
    # global _sandbox is set by sub-agent factories when they execute.
    sandbox = DockerSandbox(
        container_name=config.docker.sandbox_container_name,
    )

    system_prompt = load_prompt("decepticon")

    # Single backend: DockerSandbox provides /workspace/ AND /skills/ (skills
    # are bind-mounted into the sandbox container at /skills/, see
    # docker-compose.yml). All file I/O goes through the sandbox so the
    # langgraph process never reads from the host filesystem.
    backend = sandbox

    # Build sub-agents from existing agent factories
    from decepticon.agents.ad_operator import create_ad_operator_agent
    from decepticon.agents.analyst import create_analyst_agent
    from decepticon.agents.cloud_hunter import create_cloud_hunter_agent
    from decepticon.agents.contract_auditor import create_contract_auditor_agent
    from decepticon.agents.exploit import create_exploit_agent
    from decepticon.agents.postexploit import create_postexploit_agent
    from decepticon.agents.recon import create_recon_agent
    from decepticon.agents.reverser import create_reverser_agent

    # Wrap each sub-agent with StreamingRunnable so their tool calls, results,
    # and AI messages stream through both Python CLI (UIRenderer) and
    # LangGraph Platform HTTP API (get_stream_writer → custom events).
    #
    # Soundwave is intentionally NOT a sub-agent here: it is registered at the
    # orchestrator level (create_orchestrator) and routed to whenever
    # engagement docs are missing. Soundwave is designed standalone (no
    # SubAgentMiddleware, no bash tool — see soundwave.py module docstring),
    # so document regeneration goes through the orchestrator routing, not
    # decepticon delegation. Document edits while docs already exist are
    # handled by decepticon's FilesystemMiddleware directly.
    subagents = [
        CompiledSubAgent(
            name="recon",
            description=(
                "Reconnaissance agent. Passive/active recon, OSINT, web/cloud recon. "
                "Use for: subdomain enumeration, port scanning, service detection, "
                "vulnerability scanning, OSINT gathering. "
                "Saves results under the active engagement workspace's recon/ directory."
            ),
            runnable=StreamingRunnable(create_recon_agent(), "recon"),
        ),
        CompiledSubAgent(
            name="exploit",
            description=(
                "Exploitation agent. Initial access via web/AD attacks. "
                "Use for: SQLi, SSTI, Kerberoasting, ADCS abuse, credential attacks. "
                "Use after recon identifies attack surface. "
                "Saves results under the active engagement workspace's exploit/ directory."
            ),
            runnable=StreamingRunnable(create_exploit_agent(), "exploit"),
        ),
        CompiledSubAgent(
            name="analyst",
            description=(
                "Vulnerability research agent — the high-value discovery lane. "
                "Use for: source code review, static analysis (semgrep/bandit/gitleaks), "
                "dependency CVE sweeps, silent-patch diff hunting, fuzzing, taint "
                "analysis for SSRF/SQLi/IDOR/deserialization/prototype-pollution/"
                "command-injection/prompt-injection, and multi-hop exploit chain "
                "construction. Writes all observations into the KnowledgeGraph "
                "backend (default /workspace/kg.json, optional Neo4j) so "
                "findings survive across iterations."
            ),
            runnable=StreamingRunnable(create_analyst_agent(), "analyst"),
        ),
        CompiledSubAgent(
            name="reverser",
            description=(
                "Binary reversing specialist. Use for ELF/PE/Mach-O/firmware triage, "
                "packer detection, classified string extraction, symbol risk reports, "
                "ROP gadget inventories, and Ghidra/radare2 recon script generation. "
                "Ideal for thick clients, IoT firmware, game cheats, malware triage, "
                "and exploit dev hand-offs."
            ),
            runnable=StreamingRunnable(create_reverser_agent(), "reverser"),
        ),
        CompiledSubAgent(
            name="contract_auditor",
            description=(
                "Solidity / EVM smart contract audit specialist. Use for DeFi / "
                "smart-contract engagements: reentrancy, oracle manipulation, flash "
                "loan abuse, access control gaps, upgradeable proxies, signature "
                "replay. Runs Slither ingestion, solidity pattern scanner, and "
                "Foundry PoC test harness generation."
            ),
            runnable=StreamingRunnable(create_contract_auditor_agent(), "contract_auditor"),
        ),
        CompiledSubAgent(
            name="cloud_hunter",
            description=(
                "AWS / Azure / GCP / Kubernetes exploitation specialist. Use for "
                "IAM policy privesc, S3 bucket takeover, Kubernetes RBAC / hostPath "
                "escapes, Terraform state secret extraction, and cloud metadata "
                "pivoting after an SSRF is confirmed by recon or analyst."
            ),
            runnable=StreamingRunnable(create_cloud_hunter_agent(), "cloud_hunter"),
        ),
        CompiledSubAgent(
            name="ad_operator",
            description=(
                "Active Directory / Windows attack specialist. Use after initial "
                "internal foothold: BloodHound ingestion, Kerberoast / AS-REP roast, "
                "ADCS ESC1-ESC15 scanning, DCSync candidate detection, and multi-hop "
                "AD attack path planning. Complements postexploit for Windows "
                "engagements."
            ),
            runnable=StreamingRunnable(create_ad_operator_agent(), "ad_operator"),
        ),
        CompiledSubAgent(
            name="postexploit",
            description=(
                "Post-exploitation agent. Credential access, privilege escalation, "
                "lateral movement, C2 management. "
                "Use after initial foothold is established. "
                "Saves results under the active engagement workspace's post-exploit/ directory."
            ),
            runnable=StreamingRunnable(create_postexploit_agent(), "postexploit"),
        ),
    ]

    # ------------------------------------------------------------------
    # Phase 4 Layer 1: DECEPTICON_DISABLED_AGENTS env-var filter.
    # bin/decepticon launcher auto-populates this from the matched scope.json
    # target's disabled_specialists list. Unknown names silently ignored
    # (see _parse_disabled_agents for the logger.warning path).
    # ------------------------------------------------------------------
    _disabled = _parse_disabled_agents(os.environ.get("DECEPTICON_DISABLED_AGENTS"))
    if _disabled:
        before = [getattr(a, "name", "?") for a in subagents]
        subagents = _filter_subagents(subagents, _disabled)
        _PHASE4_LOG.info(
            "DECEPTICON_DISABLED_AGENTS filtered subagents: before=%s disabled=%s after=%s",
            before,
            sorted(_disabled),
            [getattr(a, "name", "?") for a in subagents],
        )

    # Assemble middleware stack
    # ------------------------------------------------------------------
    # Phase 4 Layer 3 + 4: PlanOnlyModeMiddleware + TierKillSwitchMiddleware.
    # Inserted BEFORE SubAgentMiddleware so they see the task() delegation
    # tool calls and tool calls dispatched downstream (per
    # decepticon-config/notes/architecture-map.md section 3).
    # ------------------------------------------------------------------
    middleware: list = [
        EngagementContextMiddleware(),
    ]
    if _PHASE4_HARDENING:
        middleware.append(PlanOnlyModeMiddleware())
    middleware.extend(
        [
            SkillsMiddleware(backend=backend, sources=["/skills/decepticon/", "/skills/shared/"]),
            FilesystemMiddleware(backend=backend),
        ]
    )
    if _PHASE4_HARDENING:
        middleware.append(TierKillSwitchMiddleware())
    middleware.extend(
        [
            SubAgentMiddleware(backend=backend, subagents=subagents),
            OPPLANMiddleware(),
        ]
    )
    if fallback_models:
        middleware.append(ModelFallbackMiddleware(*fallback_models))
    middleware.extend(
        [
            create_summarization_middleware(llm, backend),
            AnthropicPromptCachingMiddleware(unsupported_model_behavior="ignore"),
            PatchToolCallsMiddleware(),
        ]
    )

    agent = create_agent(
        llm,
        system_prompt=system_prompt,
        tools=[],
        middleware=middleware,
        name="decepticon",
    )

    # Higher recursion budget than sub-agents (100) — top-level coordinator.
    return agent.with_config({"recursion_limit": 400})


# Module-level graph for LangGraph Platform (langgraph serve)
graph = create_decepticon_agent()
