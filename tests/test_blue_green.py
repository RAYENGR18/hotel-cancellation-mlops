"""Tests du déploiement Blue/Green, sans Docker."""

import subprocess
from types import SimpleNamespace

import pytest

from pipelines import blue_green as bg

READY = '{"status": "ok", "model_loaded": true}'
NO_MODEL = '{"status": "ok", "model_loaded": false}'


@pytest.fixture
def docker(monkeypatch):
    """Faux Docker : retient la couleur active, l'état des copies et les appels."""
    fake = SimpleNamespace(
        active="blue", health={"blue": READY, "green": READY}, public=True, calls=[]
    )

    def compose(*args):
        fake.calls.append(args)
        if args[0] == "up":
            return ""
        service, command = args[2], args[3]
        if command == "cat":
            return f"set $color {fake.active};"
        if command == "sh":
            fake.active = "green" if "$color green;" in args[-1] else "blue"
            return ""
        answer = fake.health[service.removeprefix("api-")]
        if answer is None:
            raise bg.DeploymentError("conteneur arrêté")
        return answer

    monkeypatch.setattr(bg, "compose", compose)
    monkeypatch.setattr(
        bg, "public_color", lambda: fake.active if fake.public else None
    )
    # Le temps avance sans attendre vraiment.
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(bg.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(
        bg.time, "sleep", lambda seconds: setattr(clock, "now", clock.now + seconds)
    )
    return fake


def test_deploy_installs_on_the_waiting_copy_then_switches(docker):
    bg.main(["deploy"])
    installs = [call for call in docker.calls if call[0] == "up"]
    assert [call[-1] for call in installs] == ["api-green"]
    assert docker.active == "green"


@pytest.mark.parametrize("state", [None, NO_MODEL])
def test_bad_version_is_never_activated(docker, state):
    docker.health["green"] = state
    with pytest.raises(SystemExit, match="api-green"):
        bg.main(["deploy"])
    assert docker.active == "blue"
    assert not any("sh" in call for call in docker.calls)


def test_switch_is_undone_if_the_public_address_fails(docker):
    docker.public = False
    with pytest.raises(SystemExit, match="retour en arrière"):
        bg.main(["deploy"])
    assert docker.active == "blue"


def test_rollback_returns_to_the_other_copy_without_installing(docker):
    bg.main(["deploy"])
    docker.calls.clear()
    bg.main(["rollback"])
    assert docker.active == "blue"
    assert not any(call[0] == "up" for call in docker.calls)


def test_rollback_is_refused_if_the_other_copy_is_down(docker):
    docker.health["green"] = None
    with pytest.raises(SystemExit, match="ne répond pas"):
        bg.main(["rollback"])
    assert docker.active == "blue"


def test_status_shows_the_active_copy(docker, capsys):
    docker.health["green"] = NO_MODEL
    bg.main(["status"])
    assert capsys.readouterr().out.splitlines() == [
        "api-blue : prête (active)",
        "api-green : sans modèle",
    ]


def test_docker_failure_becomes_a_readable_error(monkeypatch):
    failed = SimpleNamespace(returncode=1, stdout="", stderr="service inconnu\n")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: failed)
    with pytest.raises(bg.DeploymentError, match="service inconnu"):
        bg.compose("ps")
