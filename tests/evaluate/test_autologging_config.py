import sys
import types

import pytest

from mlflow.ml_package_versions import FLAVOR_TO_MODULE_NAME
from mlflow.models.evaluation.utils import trace as trace_module
from mlflow.models.evaluation.utils.trace import configure_autologging_for_evaluation
from mlflow.utils import import_hooks
from mlflow.utils.autologging_utils import AUTOLOGGING_INTEGRATIONS, is_autolog_supported

# module name -> flavor, for every flavor that supports autologging. This is the same data the
# production code derives its registrations from, so adding a flavor to FLAVOR_TO_MODULE_NAME
# extends this module's coverage automatically.
SUPPORTED_MODULE_TO_FLAVOR = {
    module_name: flavor
    for flavor, module_name in FLAVOR_TO_MODULE_NAME.items()
    if is_autolog_supported(flavor)
}

# Modules that are already imported fire their hook synchronously at registration time
# (mlflow/utils/import_hooks/__init__.py:104-108) instead of being deferred. Which modules qualify
# depends on what the environment has installed, so the set is computed, never hardcoded.
ALREADY_IMPORTED_MODULES = [m for m in SUPPORTED_MODULE_TO_FLAVOR if m in sys.modules]
DEFERRED_MODULES = [m for m in SUPPORTED_MODULE_TO_FLAVOR if m not in sys.modules]

_UNSET = object()


@pytest.fixture(autouse=True)
def reset_global_states():
    """
    Reset the two global registries the context manager mutates.

    NB: `_post_import_hooks` must be mutated **in place**. `mlflow/models/evaluation/utils/trace.py`
    imports the dict object by value, so rebinding
    `mlflow.utils.import_hooks._post_import_hooks = {}` would silently split the finder's view of
    the registry from the view the code under test writes to.
    """

    def clean():
        for config in AUTOLOGGING_INTEGRATIONS.values():
            config.clear()
        for module_name in set(FLAVOR_TO_MODULE_NAME.values()):
            import_hooks._post_import_hooks.pop(module_name, None)

    clean()
    assert all(m not in import_hooks._post_import_hooks for m in SUPPORTED_MODULE_TO_FLAVOR)
    yield
    clean()


@pytest.fixture
def recorded_autolog_calls(monkeypatch):
    """
    Replace `get_autolog_function` with a factory of recording stubs.

    Every entry appended to the returned list is a `(flavor, kwargs)` pair, where `kwargs` holds
    only the arguments the hook actually passed. The stub declares `log_traces` because
    `_is_trace_autologging_supported` inspects the signature to decide whether the flavor is
    trace-capable, and `_kwargs_safe_invoke` filters the config down to the declared parameters.
    """
    recorded = []

    def fake_get_autolog_function(flavor):
        def autolog(log_traces=_UNSET, log_models=_UNSET, disable=_UNSET, silent=_UNSET):
            passed = {
                "log_traces": log_traces,
                "log_models": log_models,
                "disable": disable,
                "silent": silent,
            }
            recorded.append((flavor, {k: v for k, v in passed.items() if v is not _UNSET}))

        return autolog

    monkeypatch.setattr(trace_module, "get_autolog_function", fake_get_autolog_function)
    return recorded


def fire_hooks(module_name: str) -> None:
    """Fire every hook registered under ``module_name`` the way a real import would.

    `types.ModuleType` is enough because `notify_module_loaded` and the hook only read
    `module.__name__`.
    """
    for hook in import_hooks._post_import_hooks.get(module_name) or []:
        hook(types.ModuleType(module_name))


def expected_config(enable_tracing: bool) -> dict[str, bool]:
    if enable_tracing:
        return {"log_traces": True, "silent": True, "log_models": False}
    return {"disable": True}


@pytest.mark.parametrize("enable_tracing", [True, False])
@pytest.mark.parametrize("module_name", sorted(DEFERRED_MODULES))
def test_every_registered_hook_configures_its_own_module_flavor(
    recorded_autolog_calls, module_name, enable_tracing
):
    flavor = SUPPORTED_MODULE_TO_FLAVOR[module_name]

    with configure_autologging_for_evaluation(enable_tracing=enable_tracing):
        # Hooks for modules that were already imported fired during registration, so only the
        # calls made after this point can be attributed to this module's hook.
        already_fired = len(recorded_autolog_calls)
        fire_hooks(module_name)

        assert recorded_autolog_calls[already_fired:] == [(flavor, expected_config(enable_tracing))]


@pytest.mark.parametrize("enable_tracing", [True, False])
def test_already_imported_modules_configure_their_own_flavor(
    recorded_autolog_calls, enable_tracing
):
    if not ALREADY_IMPORTED_MODULES:
        pytest.skip("no autolog-capable flavor module is imported in this environment")

    with configure_autologging_for_evaluation(enable_tracing=enable_tracing):
        assert recorded_autolog_calls == [
            (SUPPORTED_MODULE_TO_FLAVOR[module_name], expected_config(enable_tracing))
            for module_name in ALREADY_IMPORTED_MODULES
        ]


def test_registered_key_set_matches_supported_modules(recorded_autolog_calls):
    before = set(import_hooks._post_import_hooks)

    with configure_autologging_for_evaluation():
        inside = set(import_hooks._post_import_hooks)

    assert set(SUPPORTED_MODULE_TO_FLAVOR) <= inside
    assert inside - before <= set(SUPPORTED_MODULE_TO_FLAVOR)


def test_hook_ignores_unmapped_module(recorded_autolog_calls):
    if not DEFERRED_MODULES:
        pytest.skip("every autolog-capable flavor module is already imported")

    with configure_autologging_for_evaluation():
        already_fired = len(recorded_autolog_calls)
        (hook,) = import_hooks._post_import_hooks[DEFERRED_MODULES[0]]

        hook(types.ModuleType("not_a_flavor_module"))

        assert recorded_autolog_calls[already_fired:] == []
