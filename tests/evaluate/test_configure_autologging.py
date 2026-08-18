import contextlib
import sys
import types
from collections.abc import Iterator
from unittest import mock

import pytest

from mlflow.models.evaluation.utils.trace import configure_autologging_for_evaluation
from mlflow.utils.autologging_utils import AUTOLOGGING_INTEGRATIONS
from mlflow.utils.import_hooks import _post_import_hooks, notify_module_loaded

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


@pytest.fixture(autouse=True)
def post_import_hooks_guard() -> Iterator[None]:
    assert _post_import_hooks == {}
    yield
    for module_name in OWNED_MODULE_NAMES:
        _post_import_hooks.pop(module_name, None)
    assert _post_import_hooks == {}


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
