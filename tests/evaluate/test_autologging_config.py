import importlib.util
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


def _find_spec_or_none(module_name: str):
    """`importlib.util.find_spec` without raising for a module whose parent isn't installed."""
    try:
        return importlib.util.find_spec(module_name)
    except (ImportError, ValueError):
        return None


def test_exit_restores_registry_snapshot(recorded_autolog_calls):
    before = dict(import_hooks._post_import_hooks)

    with configure_autologging_for_evaluation():
        pass

    assert import_hooks._post_import_hooks == before


def test_exit_preserves_already_imported_marker(recorded_autolog_calls, monkeypatch):
    """
    A `[]` value means "the module was already imported and its hooks already fired" -- it must
    survive exit unchanged, not be popped or overwritten with `None`
    (mlflow/utils/import_hooks/__init__.py:38-42).
    """
    if not DEFERRED_MODULES:
        pytest.skip("every autolog-capable flavor module is already imported")

    for module_name in DEFERRED_MODULES:
        monkeypatch.setitem(sys.modules, module_name, types.ModuleType(module_name))
        import_hooks._post_import_hooks[module_name] = []

    with configure_autologging_for_evaluation():
        pass

    for module_name in DEFERRED_MODULES:
        assert module_name in import_hooks._post_import_hooks
        assert import_hooks._post_import_hooks[module_name] == []


def test_exit_pops_keys_for_modules_imported_during_block(recorded_autolog_calls):
    before = set(import_hooks._post_import_hooks)
    absent_before = set(SUPPORTED_MODULE_TO_FLAVOR) - before

    with configure_autologging_for_evaluation():
        for module_name in DEFERRED_MODULES:
            import_hooks.notify_module_loaded(types.ModuleType(module_name))

    assert absent_before.isdisjoint(import_hooks._post_import_hooks)


def test_find_spec_stops_intercepting_after_exit(recorded_autolog_calls):
    installed_deferred_modules = [m for m in DEFERRED_MODULES if _find_spec_or_none(m) is not None]
    if not installed_deferred_modules:
        pytest.skip("no supported flavor module is both installed and not yet imported")

    module_name = installed_deferred_modules[0]
    finder = import_hooks.ImportHookFinder()

    with configure_autologging_for_evaluation():
        spec = finder.find_spec(module_name, None)
        assert isinstance(spec.loader, import_hooks._ImportHookChainedLoader)

    assert finder.find_spec(module_name, None) is None


@pytest.fixture
def autolog_writes_config(monkeypatch):
    """
    A stub whose calls write `AUTOLOGGING_INTEGRATIONS`, mimicking what a real
    `@autologging_integration`-decorated `autolog()` does. The plain recording stub used by
    `recorded_autolog_calls` never touches the registry, so it can't exercise the
    config-restoration branches in the `finally` block.
    """

    def fake_get_autolog_function(flavor):
        def autolog(log_traces=_UNSET, log_models=_UNSET, disable=_UNSET, silent=_UNSET):
            passed = {
                "log_traces": log_traces,
                "log_models": log_models,
                "disable": disable,
                "silent": silent,
            }
            AUTOLOGGING_INTEGRATIONS[flavor] = {k: v for k, v in passed.items() if v is not _UNSET}

        return autolog

    monkeypatch.setattr(trace_module, "get_autolog_function", fake_get_autolog_function)


def test_nested_entry_restores_outer_hooks(recorded_autolog_calls):
    with configure_autologging_for_evaluation():
        outer_hooks = {
            module_name: import_hooks._post_import_hooks[module_name]
            for module_name in SUPPORTED_MODULE_TO_FLAVOR
        }

        with configure_autologging_for_evaluation():
            # The inner entry's overwrite=True registration rebinds each deferred module's hook
            # list rather than mutating it (import_hooks/__init__.py:132-136), dropping the outer
            # hook because dedup compares by __name__ and every _setup_autolog shares that name.
            for module_name in DEFERRED_MODULES:
                assert import_hooks._post_import_hooks[module_name] is not outer_hooks[module_name]

        # Exiting the inner block must restore the exact outer list object, not merely an equal
        # one, and must not remove the outer registration.
        for module_name, outer_list in outer_hooks.items():
            assert import_hooks._post_import_hooks[module_name] is outer_list
        assert set(SUPPORTED_MODULE_TO_FLAVOR) <= set(import_hooks._post_import_hooks)

    # Keys are removed only once the outer block itself exits.
    assert set(SUPPORTED_MODULE_TO_FLAVOR).isdisjoint(import_hooks._post_import_hooks)


@pytest.mark.parametrize("module_name", sorted(DEFERRED_MODULES))
def test_nested_entry_hooks_still_resolve_their_own_flavor(recorded_autolog_calls, module_name):
    """
    All 29 modules share one `_setup_autolog` object per entry, and the outer and inner entries'
    hook objects both present `__name__ == "_setup_autolog"` -- the case most likely to cross-wire
    flavor resolution if the module -> flavor lookup were ever broken under nesting.
    """
    flavor = SUPPORTED_MODULE_TO_FLAVOR[module_name]

    with configure_autologging_for_evaluation():
        with configure_autologging_for_evaluation():
            already_fired = len(recorded_autolog_calls)
            fire_hooks(module_name)

            assert recorded_autolog_calls[already_fired:] == [(flavor, expected_config(True))]


def test_repeated_entry_does_not_grow_registry(recorded_autolog_calls):
    before = dict(import_hooks._post_import_hooks)

    with configure_autologging_for_evaluation():
        pass
    with configure_autologging_for_evaluation():
        pass

    assert import_hooks._post_import_hooks == before


@pytest.mark.parametrize(
    "prior_config",
    [None, {"log_traces": False, "silent": True}],
    ids=["no_prior_config", "with_prior_config"],
)
def test_exit_restores_autologging_integrations(autolog_writes_config, prior_config):
    """
    Teardown's config-restoration loop has two branches: pop the entry when there was no prior
    config (Branch B), or write the prior config back exactly (Branch A).
    """
    if not DEFERRED_MODULES:
        pytest.skip("every autolog-capable flavor module is already imported")

    module_name = DEFERRED_MODULES[0]
    flavor = SUPPORTED_MODULE_TO_FLAVOR[module_name]
    if prior_config is not None:
        AUTOLOGGING_INTEGRATIONS[flavor] = prior_config

    with configure_autologging_for_evaluation():
        fire_hooks(module_name)
        assert AUTOLOGGING_INTEGRATIONS.get(flavor) != prior_config

    assert AUTOLOGGING_INTEGRATIONS.get(flavor) == prior_config


@pytest.mark.parametrize("flavor", sorted(SUPPORTED_MODULE_TO_FLAVOR.values()))
def test_disabled_flavor_registers_no_hook(recorded_autolog_calls, flavor):
    module_name = FLAVOR_TO_MODULE_NAME[flavor]
    AUTOLOGGING_INTEGRATIONS[flavor] = {"disable": True}

    with configure_autologging_for_evaluation():
        assert module_name not in import_hooks._post_import_hooks
        assert set(SUPPORTED_MODULE_TO_FLAVOR) - {module_name} <= set(
            import_hooks._post_import_hooks
        )
