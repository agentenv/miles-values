"""Focused source-level tests for the bounded value-island Megatron hooks.

These tests intentionally parse the two Megatron integration modules instead
of importing them. Importing ``model.py`` on a CPU-only test host requires the
full Megatron runtime, while the contracts below are primarily about exact
hook arguments, guards, and lifecycle ordering.
"""

import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]


def _parse(relative_path: str) -> ast.Module:
    return ast.parse((REPO_ROOT / relative_path).read_text())


def _function(tree: ast.AST, name: str) -> ast.FunctionDef:
    matches = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name]
    assert len(matches) == 1, f"expected one {name}, found {len(matches)}"
    return matches[0]


def _calls(node: ast.AST, function_name: str) -> list[ast.Call]:
    return [
        candidate
        for candidate in ast.walk(node)
        if isinstance(candidate, ast.Call)
        and (
            (isinstance(candidate.func, ast.Name) and candidate.func.id == function_name)
            or (isinstance(candidate.func, ast.Attribute) and candidate.func.attr == function_name)
        )
    ]


def _single_call(node: ast.AST, function_name: str) -> ast.Call:
    matches = _calls(node, function_name)
    assert len(matches) == 1, f"expected one {function_name} call, found {len(matches)}"
    return matches[0]


def _contains_call(node: ast.AST, function_name: str) -> bool:
    return bool(_calls(node, function_name))


def _assert_distributed_optimizer_guard(node: ast.AST) -> None:
    checks = _calls(node, "isinstance")
    assert any(
        len(check.args) == 2
        and isinstance(check.args[0], ast.Name)
        and check.args[0].id == "optim_instance"
        and isinstance(check.args[1], ast.Name)
        and check.args[1].id == "DistributedOptimizer"
        for check in checks
    )


def _is_offload_guard(node: ast.AST) -> bool:
    expected = ast.parse("args.offload_optimizer_states and not disable_optimizer", mode="eval").body
    return isinstance(node, ast.If) and ast.dump(node.test, include_attributes=False) == ast.dump(
        expected, include_attributes=False
    )


def test_registers_both_value_island_hook_arguments_as_optional_strings():
    tree = _parse("miles/utils/arguments.py")
    plugin_args = _function(tree, "add_custom_megatron_plugins_arguments")
    add_argument_calls = {
        call.args[0].value: call
        for call in _calls(plugin_args, "add_argument")
        if call.args and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str)
    }

    for option in (
        "--custom-megatron-after-model-init-hook-path",
        "--custom-megatron-after-train-step-hook-path",
    ):
        call = add_argument_calls[option]
        keywords = {keyword.arg: keyword.value for keyword in call.keywords}
        assert isinstance(keywords["type"], ast.Name) and keywords["type"].id == "str"
        assert isinstance(keywords["default"], ast.Constant) and keywords["default"].value is None


def test_after_model_init_hook_is_immediate_all_rank_boundary_with_exact_arguments():
    tree = _parse("miles/backends/megatron_utils/actor.py")
    init = _function(tree, "init")

    initialize_statement_index = next(
        index
        for index, statement in enumerate(init.body)
        if _contains_call(statement, "initialize_model_and_optimizer")
    )
    hook_statement = init.body[initialize_statement_index + 1]
    assert isinstance(hook_statement, ast.If)
    assert ast.unparse(hook_statement.test) == "args.custom_megatron_after_model_init_hook_path"
    assert _contains_call(hook_statement, "load_function")

    hook_call = _single_call(hook_statement, "custom_after_model_init_hook")
    assert [ast.unparse(arg) for arg in hook_call.args] == [
        "args",
        "role",
        "self.model",
        "self.optimizer",
        "self.opt_param_scheduler",
    ]

    # The hook is a top-level init statement, not hidden behind a main-rank
    # branch, and it precedes CP setup, verification, backup, and sleep.
    assert _contains_call(init.body[initialize_statement_index + 2], "get_parallel_state")
    later_calls = [
        call
        for statement in init.body[initialize_statement_index + 2 :]
        for call in ast.walk(statement)
        if isinstance(call, ast.Call)
    ]
    assert all(
        hook_call.lineno < call.lineno for call in later_calls if ast.unparse(call.func).endswith(("backup", "sleep"))
    )


def test_before_hook_precedes_offload_zero_grad_release_and_forward():
    tree = _parse("miles/backends/megatron_utils/model.py")
    train_one_step = _function(tree, "train_one_step")

    before_hook = _single_call(train_one_step, "custom_before_train_step_hook")
    offload = _single_call(train_one_step, "offload_states")
    zero_grad_buffer = min(_calls(train_one_step, "zero_grad_buffer"), key=lambda call: call.lineno)
    zero_grad_calls = _calls(train_one_step, "zero_grad")
    release = _single_call(train_one_step, "release_offloaded_gpu_states")
    forward_backward = _single_call(train_one_step, "forward_backward_func")

    assert [ast.unparse(arg) for arg in before_hook.args] == [
        "args",
        "rollout_id",
        "step_id",
        "model",
        "optimizer",
        "opt_param_scheduler",
    ]
    assert before_hook.lineno < offload.lineno < zero_grad_buffer.lineno
    initial_zero_grad_calls = [call for call in zero_grad_calls if call.lineno < release.lineno]
    assert initial_zero_grad_calls
    assert all(offload.lineno < call.lineno < release.lineno for call in initial_zero_grad_calls)
    assert zero_grad_buffer.lineno < release.lineno < forward_backward.lineno

    for lifecycle_call in (offload, release):
        guard = next(
            statement
            for statement in train_one_step.body
            if isinstance(statement, ast.If) and lifecycle_call in list(ast.walk(statement))
        )
        assert _is_offload_guard(guard)
        _assert_distributed_optimizer_guard(guard)


def test_supervised_tokens_sum_original_mask_values_once_for_vpp():
    tree = _parse("miles/backends/megatron_utils/model.py")
    train_one_step = _function(tree, "train_one_step")
    forward_step = next(
        statement
        for statement in train_one_step.body
        if isinstance(statement, ast.FunctionDef) and statement.name == "forward_step"
    )

    assert any(
        isinstance(statement, ast.Nonlocal) and "supervised_tokens" in statement.names
        for statement in forward_step.body
    )
    canonical_guard = next(
        statement
        for statement in forward_step.body
        if isinstance(statement, ast.If)
        and ast.unparse(statement.test) == "current_data_iterator is primary_data_iterator"
    )
    accumulation = next(statement for statement in canonical_guard.body if isinstance(statement, ast.AugAssign))
    assert isinstance(accumulation.target, ast.Name) and accumulation.target.id == "supervised_tokens"

    expression = ast.unparse(accumulation.value)
    assert any(
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == "batch"
        and isinstance(node.slice, ast.Constant)
        and node.slice.value == "loss_masks"
        for node in ast.walk(accumulation.value)
    )
    assert "full_loss_masks" not in expression
    assert "count_nonzero" not in expression

    class _Mask:
        def __init__(self, value):
            self.value = value

        def sum(self):
            return self

        def __add__(self, other):
            other_value = other.value if isinstance(other, _Mask) else other
            return _Mask(self.value + other_value)

        def __radd__(self, other):
            return self + other

        def item(self):
            return self.value

    # A fractional non-binary value distinguishes summing mask values from
    # counting nonzero entries or coercing each partial sum to int.
    primary_iterator = object()
    secondary_iterator = object()
    environment = {
        "batch": {"loss_masks": [_Mask(0), _Mask(2.5), _Mask(5)]},
        "current_data_iterator": primary_iterator,
        "primary_data_iterator": primary_iterator,
        "supervised_tokens": 0,
    }
    guarded_accumulation = compile(
        ast.fix_missing_locations(ast.Module(body=[canonical_guard], type_ignores=[])),
        "<supervised-token-guard>",
        "exec",
    )
    exec(guarded_accumulation, environment)
    assert environment["supervised_tokens"].item() == 7.5

    environment["current_data_iterator"] = secondary_iterator
    exec(guarded_accumulation, environment)
    assert environment["supervised_tokens"].item() == 7.5


def test_offload_fragments_execute_only_for_distributed_optimizer_and_flag():
    tree = _parse("miles/backends/megatron_utils/model.py")
    train_one_step = _function(tree, "train_one_step")
    lifecycle_guards = [
        statement
        for statement in train_one_step.body
        if _is_offload_guard(statement)
        and (_contains_call(statement, "offload_states") or _contains_call(statement, "release_offloaded_gpu_states"))
    ]
    assert len(lifecycle_guards) == 2

    events = []

    class _DistributedOptimizer:
        def offload_states(self):
            events.append("dist-offload")

        def release_offloaded_gpu_states(self):
            events.append("dist-release")

    class _OtherOptimizer:
        def offload_states(self):
            events.append("other-offload")

        def release_offloaded_gpu_states(self):
            events.append("other-release")

    class _Args:
        offload_optimizer_states = True

    class _Optimizer:
        chained_optimizers = [_DistributedOptimizer(), _OtherOptimizer()]

    environment = {
        "args": _Args(),
        "disable_optimizer": False,
        "optimizer": _Optimizer(),
        "DistributedOptimizer": _DistributedOptimizer,
    }
    for guard in lifecycle_guards:
        fragment = ast.fix_missing_locations(ast.Module(body=[guard], type_ignores=[]))
        exec(compile(fragment, "<optimizer-offload-fragment>", "exec"), environment)
    assert events == ["dist-offload", "dist-release"]

    events.clear()
    environment["args"].offload_optimizer_states = False
    for guard in lifecycle_guards:
        fragment = ast.fix_missing_locations(ast.Module(body=[guard], type_ignores=[]))
        exec(compile(fragment, "<optimizer-offload-disabled-fragment>", "exec"), environment)
    assert events == []


def test_after_step_hook_runs_after_grad_release_and_cache_clear():
    tree = _parse("miles/backends/megatron_utils/model.py")
    train_one_step = _function(tree, "train_one_step")
    valid_step_guard = next(
        statement
        for statement in train_one_step.body
        if isinstance(statement, ast.If) and ast.unparse(statement.test) == "not disable_optimizer and valid_step"
    )

    optimizer_step = next(
        call
        for call in _calls(valid_step_guard, "step")
        if isinstance(call.func, ast.Attribute) and ast.unparse(call.func.value) == "optimizer"
    )
    scheduler_step = next(
        call
        for call in _calls(valid_step_guard, "step")
        if isinstance(call.func, ast.Attribute) and ast.unparse(call.func.value) == "opt_param_scheduler"
    )
    after_hook = _single_call(train_one_step, "custom_after_train_step_hook")
    item_call = _single_call(valid_step_guard, "item")
    assert optimizer_step.lineno < scheduler_step.lineno < item_call.lineno
    assert [ast.unparse(arg) for arg in after_hook.args] == [
        "args",
        "rollout_id",
        "step_id",
        "model",
        "optimizer",
        "opt_param_scheduler",
        "after_train_step_supervised_tokens",
    ]

    all_after_hooks = _calls(train_one_step, "custom_after_train_step_hook")
    assert all_after_hooks == [after_hook]
    first_release_after_update = min(
        call.lineno
        for call in _calls(train_one_step, "zero_grad_buffer") + _calls(train_one_step, "zero_grad")
        if call.lineno > optimizer_step.lineno
    )
    clear_call = _single_call(train_one_step, "clear_memory")
    assert item_call.lineno < first_release_after_update < clear_call.lineno < after_hook.lineno

    hook_guard = next(
        statement
        for statement in train_one_step.body
        if isinstance(statement, ast.If)
        and ast.unparse(statement.test) == "custom_after_train_step_hook is not None"
    )
    assert after_hook in _calls(hook_guard, "custom_after_train_step_hook")


def test_finalize_grad_wrapper_clears_backward_state_before_distributed_reload():
    tree = _parse("miles/backends/megatron_utils/model.py")
    train = _function(tree, "train")
    offload_guard = next(statement for statement in train.body if _is_offload_guard(statement))
    wrapper = next(
        statement
        for statement in offload_guard.body
        if isinstance(statement, ast.FunctionDef) and statement.name == "finalize_model_grads_with_state_reload"
    )

    reload_call = _single_call(wrapper, "reload_offloaded_states")
    base_finalize_call = _single_call(wrapper, "base_finalize_model_grads_func")
    # Native 256K training must let Megatron finalize gradients and clear
    # backward temporaries before the large optimizer-state H2D restore.
    assert base_finalize_call.lineno < reload_call.lineno
    _assert_distributed_optimizer_guard(wrapper)

    assignments = [statement for statement in offload_guard.body if isinstance(statement, ast.Assign)]
    assert any(
        ast.unparse(statement.targets[0]) == "base_finalize_model_grads_func"
        and ast.unparse(statement.value) == "config.finalize_model_grads_func"
        for statement in assignments
    )
    assert any(
        ast.unparse(statement.targets[0]) == "config.finalize_model_grads_func"
        and ast.unparse(statement.value) == "finalize_model_grads_with_state_reload"
        for statement in assignments
    )

    events = []

    class _DistributedOptimizer:
        def reload_offloaded_states(self):
            events.append("dist-reload")

    class _OtherOptimizer:
        def reload_offloaded_states(self):
            events.append("other-reload")

    class _Optimizer:
        chained_optimizers = [_DistributedOptimizer(), _OtherOptimizer()]

    def _base_finalize(*args, **kwargs):
        events.append(("base-finalize", args, kwargs))
        return "finalized"

    environment = {
        "optimizer": _Optimizer(),
        "DistributedOptimizer": _DistributedOptimizer,
        "base_finalize_model_grads_func": _base_finalize,
    }
    wrapper_module = ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[]))
    exec(compile(wrapper_module, "<finalize-grad-wrapper>", "exec"), environment)
    result = environment["finalize_model_grads_with_state_reload"]("model", async_grad_reduce=True)

    assert result == "finalized"
    assert events == [
        ("base-finalize", ("model",), {"async_grad_reduce": True}),
        "dist-reload",
    ]
