import contextlib
import sys
import types
from collections.abc import Callable, Iterator
from unittest import mock

import pytest

from mlflow.models.evaluation.utils.trace import configure_autologging_for_evaluation
from mlflow.utils.autologging_utils import AUTOLOGGING_INTEGRATIONS
from mlflow.utils.import_hooks import (
    _post_import_hooks,
    notify_module_loaded,
    register_post_import_hook,
)

# Stub flavors owned by this test module. Insertion order is load bearing: "stub_omega"
# is the last key, the position `bedrock` occupies in the real `FLAVOR_TO_MODULE_NAME`,
# and therefore the flavor every deferred hook resolved to before the fix.
STUB_FLAVOR_TO_MODULE = {
    "stub_alpha": "stub_alpha_lib",
    "stub_beta": "stub_beta_lib",
    "stub_unused": "stub_unused_lib",
    "stub_omega": "stub_omega_lib",
}

# Never registered by `configure_autologging_for_evaluation`. Used to hand a hook a
# module it cannot resolve, the way a hook left behind by an earlier window would be.
STUB_UNREGISTERED_MODULE = "stub_unregistered_lib"

OWNED_MODULE_NAMES = (*STUB_FLAVOR_TO_MODULE.values(), STUB_UNREGISTERED_MODULE)


def _reference_autolog(
    log_traces: bool = True,
    log_models: bool = True,
    silent: bool = False,
    disable: bool = False,
) -> None:
    """Signature template for the stub ``autolog`` functions.

    `_is_trace_autologging_supported` and `_kwargs_safe_invoke` both read the autolog
    function's signature, so a bare `MagicMock` — whose signature is `(*args, **kwargs)` —
    would make `_should_enable_tracing` return `False` and silently route every test down
    the `autolog(disable=True)` branch.
    """


def _reference_import_hook(module: types.ModuleType) -> None:
    """Signature template for post-import hooks owned by callers other than MLflow eval."""


def _hooks_snapshot() -> dict[str, list[Callable[[types.ModuleType], None]] | None]:
    """Copy the hook registry, hook lists included, so in-place mutation is detectable."""
    return {
        module_name: hooks if hooks is None else list(hooks)
        for module_name, hooks in _post_import_hooks.items()
    }


@pytest.fixture(autouse=True)
def post_import_hooks_guard() -> Iterator[None]:
    """Assert this module leaves the process-wide hook registry exactly as it found it.

    The registry is never empty in a full test session: importing
    `mlflow.models.evaluation.evaluator_registry` registers a hook on the registry
    module itself, which leaves a permanent entry nothing removes. So the guard diffs
    against the entries present at setup instead of demanding an empty registry.
    """
    assert not set(OWNED_MODULE_NAMES) & _post_import_hooks.keys()
    entries_before = _hooks_snapshot()
    yield
    for module_name in OWNED_MODULE_NAMES:
        _post_import_hooks.pop(module_name, None)
    assert _hooks_snapshot() == entries_before


@contextlib.contextmanager
def stub_flavors(
    flavor_to_module: dict[str, str], *, autolog_supported: bool = True
) -> Iterator[dict[str, mock.MagicMock]]:
    """Replace the real flavor registry with `flavor_to_module`, yielding a stub per flavor."""
    stubs = {flavor: mock.create_autospec(_reference_autolog) for flavor in flavor_to_module}
    with (
        mock.patch("mlflow.models.evaluation.utils.trace.FLAVOR_TO_MODULE_NAME", flavor_to_module),
        mock.patch(
            "mlflow.models.evaluation.utils.trace.is_autolog_supported",
            return_value=autolog_supported,
        ),
        mock.patch(
            "mlflow.models.evaluation.utils.trace.get_autolog_function", side_effect=stubs.get
        ),
        # Keeps `global_config_snapshot` empty so the AUTOLOGGING_INTEGRATIONS restore
        # loop sees no diff, and keeps the one-shot info message from leaking across tests.
        mock.patch.dict(AUTOLOGGING_INTEGRATIONS, {}, clear=True),
        mock.patch("mlflow.models.evaluation.utils.trace._SHOWN_TRACE_MESSAGE_BEFORE", False),
    ):
        yield stubs


def fire_hooks_registered_for(module_name: str, hook_input: object) -> None:
    """Call the post-import hooks registered for `module_name` with `hook_input`.

    Unlike `notify_module_loaded`, this does not derive the argument from the registry
    key, so it can hand a hook an object the hook is unable to resolve to a flavor.
    """
    for hook in _post_import_hooks.get(module_name) or []:
        hook(hook_input)


def test_deferred_hooks_configure_their_own_flavor():
    with stub_flavors(STUB_FLAVOR_TO_MODULE) as stubs:
        with configure_autologging_for_evaluation():
            stubs["stub_alpha"].assert_not_called()
            stubs["stub_beta"].assert_not_called()
            stubs["stub_omega"].assert_not_called()

            # Reverse registration order: firing in registration order hides the defect,
            # because the shared closure cell still holds the flavor being fired.
            notify_module_loaded(types.ModuleType("stub_omega_lib"))
            notify_module_loaded(types.ModuleType("stub_beta_lib"))
            notify_module_loaded(types.ModuleType("stub_alpha_lib"))

    stubs["stub_alpha"].assert_called_once_with(log_traces=True, silent=True, log_models=False)
    stubs["stub_beta"].assert_called_once_with(log_traces=True, silent=True, log_models=False)
    stubs["stub_omega"].assert_called_once_with(log_traces=True, silent=True, log_models=False)
    stubs["stub_unused"].assert_not_called()


def test_already_imported_module_configures_its_own_flavor(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "stub_alpha_lib", types.ModuleType("stub_alpha_lib"))

    with stub_flavors(STUB_FLAVOR_TO_MODULE) as stubs:
        with configure_autologging_for_evaluation():
            pass

    stubs["stub_alpha"].assert_called_once_with(log_traces=True, silent=True, log_models=False)
    stubs["stub_beta"].assert_not_called()
    stubs["stub_unused"].assert_not_called()
    stubs["stub_omega"].assert_not_called()


@pytest.mark.parametrize(
    ("autolog_supported", "hook_input"),
    [
        pytest.param(False, types.ModuleType("stub_alpha_lib"), id="no_flavor_registered"),
        pytest.param(True, object(), id="input_without_dunder_name"),
        pytest.param(
            True, types.ModuleType(STUB_UNREGISTERED_MODULE), id="module_absent_from_registry"
        ),
    ],
)
def test_hook_ignores_unresolvable_input(autolog_supported: bool, hook_input: object):
    with stub_flavors(STUB_FLAVOR_TO_MODULE, autolog_supported=autolog_supported) as stubs:
        with configure_autologging_for_evaluation():
            fire_hooks_registered_for("stub_alpha_lib", hook_input)

    stubs["stub_alpha"].assert_not_called()
    stubs["stub_beta"].assert_not_called()
    stubs["stub_unused"].assert_not_called()
    stubs["stub_omega"].assert_not_called()


@pytest.mark.parametrize(
    "imported_module_name",
    [
        pytest.param("stub_alpha_lib", id="hook_fired_inside_window"),
        pytest.param(STUB_UNREGISTERED_MODULE, id="no_hook_fired_inside_window"),
    ],
)
def test_teardown_removes_modules_that_had_no_earlier_hook(imported_module_name: str):
    with stub_flavors(STUB_FLAVOR_TO_MODULE):
        with configure_autologging_for_evaluation():
            notify_module_loaded(types.ModuleType(imported_module_name))

    assert "stub_alpha_lib" not in _post_import_hooks
    assert "stub_beta_lib" not in _post_import_hooks
    assert "stub_unused_lib" not in _post_import_hooks
    assert "stub_omega_lib" not in _post_import_hooks
    assert None not in _post_import_hooks.values()


def test_teardown_keeps_empty_marker_when_earlier_hooks_fired(monkeypatch: pytest.MonkeyPatch):
    earlier_hook = mock.create_autospec(_reference_import_hook)
    later_hook = mock.create_autospec(_reference_import_hook)
    # Direct assignment is the codebase convention for seeding a deferred hook list
    # without letting `register_post_import_hook` fire it. See
    # tests/tracking/fluent/test_fluent_autolog.py:146-147.
    _post_import_hooks["stub_alpha_lib"] = [earlier_hook]
    already_imported = types.ModuleType("stub_alpha_lib")
    monkeypatch.setitem(sys.modules, "stub_alpha_lib", already_imported)

    with stub_flavors(STUB_FLAVOR_TO_MODULE):
        with configure_autologging_for_evaluation():
            notify_module_loaded(types.ModuleType("stub_alpha_lib"))

    assert _post_import_hooks["stub_alpha_lib"] == []

    # The empty marker means "already imported", so a later registration fires at once
    # instead of being appended to a list that will never fire again.
    register_post_import_hook(later_hook, "stub_alpha_lib", overwrite=True)
    later_hook.assert_called_once_with(already_imported)


def test_teardown_restores_unfired_earlier_hooks():
    earlier_hook = mock.create_autospec(_reference_import_hook)
    _post_import_hooks["stub_alpha_lib"] = [earlier_hook]

    with stub_flavors(STUB_FLAVOR_TO_MODULE):
        with configure_autologging_for_evaluation():
            pass

    assert _post_import_hooks["stub_alpha_lib"] == [earlier_hook]
    earlier_hook.assert_not_called()
