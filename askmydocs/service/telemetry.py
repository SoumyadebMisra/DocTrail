"""Send explicit, timing-only query spans to LangSmith when enabled."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, wraps
import logging

from langsmith import Client, agent_address
from langsmith.run_trees import RunTree

from askmydocs.settings import setting


LOGGER = logging.getLogger(__name__)
_ACTIVE_SPAN = ContextVar("doctrail_trace_span", default=None)


@lru_cache(maxsize=1)
def _client(key, endpoint):
    return Client(api_key=key, api_url=endpoint, hide_inputs=True, hide_outputs=True,
                  omit_traced_runtime_info=True)


@lru_cache(maxsize=4)
def _agent_settings_complete(has_agent, has_environment):
    if has_agent == has_environment:
        return True
    LOGGER.warning("LangSmith tracing needs LANGSMITH_AGENT_ID and LANGSMITH_AGENT_ENVIRONMENT together")
    return False


@contextmanager
def _record(start_run):
    try:
        run = start_run()
        run.post()
    except Exception:
        LOGGER.warning("Could not start a LangSmith timing span")
        yield
        return

    token = _ACTIVE_SPAN.set(run)
    error = None
    try:
        yield
    except BaseException as failure:
        # Exceptions can contain filenames, cell data, or provider response text.
        error = type(failure).__name__
        raise
    finally:
        _ACTIVE_SPAN.reset(token)
        try:
            run.end(error=error)
            run.patch()
        except Exception:
            LOGGER.warning("Could not finish a LangSmith timing span")


def trace_query(name):
    """Trace an API request without capturing its arguments or return value."""
    def decorate(handler):
        @wraps(handler)
        async def traced(*args, **kwargs):
            key = setting("LANGSMITH_API_KEY").strip()
            if setting("LANGSMITH_TRACING").strip().lower() != "true" or not key:
                return await handler(*args, **kwargs)

            endpoint = setting("LANGSMITH_ENDPOINT").strip() or "https://api.smith.langchain.com"
            agent_id = setting("LANGSMITH_AGENT_ID").strip()
            environment = setting("LANGSMITH_AGENT_ENVIRONMENT").strip()
            if not _agent_settings_complete(bool(agent_id), bool(environment)):
                return await handler(*args, **kwargs)

            def root_run():
                client = _client(key, endpoint)
                if agent_id:
                    return RunTree(name=name, address=agent_address(agent_id, environment), ls_client=client)
                project = setting("LANGSMITH_PROJECT").strip() or "doctrail"
                return RunTree(name=name, project_name=project, ls_client=client)

            with _record(root_run):
                return await handler(*args, **kwargs)

        return traced

    return decorate


@contextmanager
def trace_stage(name):
    parent = _ACTIVE_SPAN.get()
    if parent is None:
        yield
        return
    with _record(lambda: parent.create_child(name)):
        yield
