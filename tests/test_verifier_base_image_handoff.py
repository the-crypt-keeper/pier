"""A verifier whose Dockerfile declares `ARG BASE_IMAGE` is built on the rebuilt task image (MaxxBench)."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from pier.trial.trial import Trial


def _fake_trial(tests_dir: Path, image: str | None):
    seen = {}

    async def verify_in(env_config, build_context, **kwargs):
        seen["context"] = build_context
        compose = build_context / "docker-compose.yaml"
        seen["compose"] = json.loads(compose.read_text()) if compose.exists() else None
        seen["dockerfile"] = (build_context / "Dockerfile").read_text()
        return "verified"

    fake = SimpleNamespace(
        _verifier_env_build_context=lambda step_cfg: tests_dir,
        _environment=SimpleNamespace(built_image_name=image),
        _verify_in_separate_environment=verify_in,
    )
    return fake, seen


def _call(fake):
    return asyncio.run(Trial._verify_with_separate_environment(
        fake, None, key="k", step_cfg=None, verifier_env=None, artifacts_dir=Path("/nonexistent")))


def test_base_image_arg_hands_over_the_rebuilt_image_in_a_copy(tmp_path):
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "Dockerfile").write_text("ARG BASE_IMAGE\nFROM ${BASE_IMAGE}\n")
    fake, seen = _fake_trial(tests_dir, "pier-task-main:abc")
    assert _call(fake) == "verified"
    assert seen["context"] != tests_dir
    assert seen["compose"] == {"services": {"main": {"build": {"args": {"BASE_IMAGE": "pier-task-main:abc"}}}}}
    assert not (tests_dir / "docker-compose.yaml").exists()          # the task tree is never edited
    assert not seen["context"].exists()                              # the copy is gone after verify


def test_without_the_arg_the_tests_dir_is_used_as_is(tmp_path):
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "Dockerfile").write_text("FROM public.ecr.aws/x/y:v1\n")
    fake, seen = _fake_trial(tests_dir, None)
    assert _call(fake) == "verified"
    assert seen["context"] == tests_dir and seen["compose"] is None


def test_the_arg_without_a_rebuilt_image_is_refused(tmp_path):
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "Dockerfile").write_text("ARG BASE_IMAGE\nFROM ${BASE_IMAGE}\n")
    fake, _ = _fake_trial(tests_dir, None)
    with pytest.raises(RuntimeError, match="rebuilt Docker task image"):
        _call(fake)


def test_an_existing_verifier_compose_file_is_never_replaced(tmp_path):
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "Dockerfile").write_text("ARG BASE_IMAGE\nFROM ${BASE_IMAGE}\n")
    (tests_dir / "docker-compose.yaml").write_text("services: {}\n")
    fake, _ = _fake_trial(tests_dir, "img")
    with pytest.raises(RuntimeError, match="existing verifier Compose"):
        _call(fake)


def test_built_image_name_is_the_compose_tag_of_this_session_or_the_prebuilt_image():
    from pier.environments.docker.docker import DockerEnvironment
    env = SimpleNamespace(_use_prebuilt=False, session_id="Task-Name__AbC123",
                          task_env_config=SimpleNamespace(docker_image="public.ecr.aws/x/y:v1"))
    assert DockerEnvironment.built_image_name.fget(env) == "task-name__abc123-main"
    env._use_prebuilt = True
    assert DockerEnvironment.built_image_name.fget(env) == "public.ecr.aws/x/y:v1"


def test_cleanup_removes_the_agent_image_a_separate_verifier_kept():
    calls = []

    async def stop(delete):
        calls.append(("stop", delete))

    async def remove():
        calls.append(("remove",))

    env = SimpleNamespace(stop=stop, remove_built_image=remove)
    fake = SimpleNamespace(
        _is_agent_environment_stopped=False, _environment=env,
        config=SimpleNamespace(environment=SimpleNamespace(delete=True), trial_name="t"),
    )
    asyncio.run(Trial._stop_agent_environment(fake, keep_images=True))
    assert calls == [("stop", False)] and fake._agent_images_kept is True
    asyncio.run(Trial._stop_agent_environment(fake))              # cleanup's own stop: returns early
    assert calls == [("stop", False)]


def test_remove_built_image_runs_the_down_rmi_the_kept_stop_skipped():
    from pier.environments.docker.docker import DockerEnvironment
    seen = []

    async def compose(cmd, check=True, timeout_sec=None):
        seen.append(cmd)

    env = SimpleNamespace(_run_docker_compose_command=compose, logger=SimpleNamespace(warning=print))
    asyncio.run(DockerEnvironment.remove_built_image(env))
    assert seen == [["down", "--rmi", "local", "--volumes", "--remove-orphans"]]


def test_a_committed_compose_that_only_pins_base_image_is_replaced_in_the_copy(tmp_path):
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "Dockerfile").write_text("ARG BASE_IMAGE\nFROM ${BASE_IMAGE}\n")
    stale = "services:\n  main:\n    build:\n      args:\n        BASE_IMAGE: hb__datacurve-x__agent-9db111e0f51ec78c\n"
    (tests_dir / "docker-compose.yaml").write_text(stale)
    fake, seen = _fake_trial(tests_dir, "x__abc-main")
    assert _call(fake) == "verified"
    assert seen["compose"] == {"services": {"main": {"build": {"args": {"BASE_IMAGE": "x__abc-main"}}}}}
    assert (tests_dir / "docker-compose.yaml").read_text() == stale          # the task tree is never edited


def test_a_committed_compose_with_anything_more_is_still_refused(tmp_path):
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "Dockerfile").write_text("ARG BASE_IMAGE\nFROM ${BASE_IMAGE}\n")
    (tests_dir / "docker-compose.yaml").write_text(
        "services:\n  main:\n    build:\n      args:\n        BASE_IMAGE: a\n    environment: {X: 1}\n")
    fake, _ = _fake_trial(tests_dir, "img")
    with pytest.raises(RuntimeError, match="existing verifier Compose"):
        _call(fake)
