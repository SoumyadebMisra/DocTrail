"""Send explicit, timing-only query spans to LangSmith when enabled."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, wraps
import logging

from langsmith import Client
from langsmith.run_trees import RunTree

from askmydocs.settings import setting


LOGGER = logging.getLogger(__name__)
_ACTIVE_SPAN = ContextVar("doctrail_trace_span", default=None)


@lru_cache(maxsize=1)
def _client(key, endpoint):
    return Client(api_key=key, api_url=endpoint, hide_inputs=True, hide_outputs=True,
                  omit_traced_runtime_info=True)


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

            project = setting("LANGSMITH_PROJECT").strip() or "doctrail"
            endpoint = setting("LANGSMITH_ENDPOINT").strip() or "https://api.smith.langchain.com"
            with _record(lambda: RunTree(name=name, project_name=project, ls_client=_client(key, endpoint))):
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
