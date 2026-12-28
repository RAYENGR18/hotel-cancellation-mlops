"""Déploiement Blue/Green de l'API, sans coupure.

Deux copies de l'API tournent : une reçoit les requêtes, l'autre attend. La
nouvelle version est installée sur celle qui attend, vérifiée, puis activée.

Usage :
    python -m pipelines.blue_green status      # copie active et état des deux
    python -m pipelines.blue_green deploy      # installe, vérifie, puis bascule
    python -m pipelines.blue_green rollback    # revient à l'autre copie
"""

import argparse
import json
import subprocess
import time
import urllib.request

COLORS = ("blue", "green")
COLOR_FILE = "/etc/nginx/active/color.conf"
PUBLIC_URL = "http://127.0.0.1:8000/health"
HEALTH_CODE = (
    "import urllib.request as u; "
    "print(u.urlopen('http://127.0.0.1:8000/health', timeout=3).read().decode())"
)


class DeploymentError(Exception):
    """Le déploiement est arrêté : la version active n'a pas changé."""


def compose(*args: str) -> str:
    """Lance une commande docker compose et renvoie ce qu'elle affiche."""
    result = subprocess.run(
        ["docker", "compose", *args], capture_output=True, encoding="utf-8"
    )
    if result.returncode != 0:
        raise DeploymentError(result.stderr.strip() or "Échec de docker compose")
    return result.stdout


def other(color: str) -> str:
    """Renvoie l'autre couleur."""
    return COLORS[1 - COLORS.index(color)]


def active_color() -> str:
    """Lit dans Nginx la couleur qui reçoit les requêtes."""
    content = compose("exec", "-T", "nginx", "cat", COLOR_FILE)
    for color in COLORS:
        if color in content:
            return color
    raise DeploymentError(f"Couleur active illisible : {content!r}")


def health(color: str) -> dict | None:
    """Interroge directement une copie, ou renvoie None si elle ne répond pas."""
    try:
        return json.loads(
            compose("exec", "-T", f"api-{color}", "python", "-c", HEALTH_CODE)
        )
    except (DeploymentError, ValueError):
        return None


def check(color: str, timeout: float = 90) -> None:
    """Attend que la copie réponde avec un modèle chargé, sinon s'arrête."""
    deadline = time.monotonic() + timeout
    while (state := health(color)) is None:
        if time.monotonic() >= deadline:
            raise DeploymentError(f"api-{color} ne répond pas")
        time.sleep(2)
    if not state["model_loaded"]:
        raise DeploymentError(f"api-{color} répond, mais sans modèle")


def set_color(color: str) -> None:
    """Change la couleur dans Nginx, qui termine d'abord les requêtes en cours."""
    # Écrire à côté puis renommer : Nginx ne lit jamais un fichier incomplet.
    script = (
        f"echo 'set $color {color};' > {COLOR_FILE}.new"
        f" && mv {COLOR_FILE}.new {COLOR_FILE} && nginx -t && nginx -s reload"
    )
    compose("exec", "-T", "nginx", "sh", "-c", script)


def public_color() -> str | None:
    """Couleur qui répond réellement à l'adresse publique."""
    try:
        with urllib.request.urlopen(PUBLIC_URL, timeout=3) as response:
            return response.headers.get("X-API-Color")
    except OSError:
        return None


def switch(target: str, attempts: int = 10) -> None:
    """Bascule vers une copie, et revient en arrière si elle ne répond pas."""
    set_color(target)
    for _ in range(attempts):
        if public_color() == target:
            return
        time.sleep(1)
    set_color(other(target))
    raise DeploymentError(f"{target} ne répond pas en public : retour en arrière")


def status() -> None:
    """Affiche la copie active et l'état des deux."""
    active = active_color()
    for color in COLORS:
        state = health(color)
        if state is None:
            text = "ne répond pas"
        else:
            text = "prête" if state["model_loaded"] else "sans modèle"
        print(f"api-{color} : {text}{' (active)' if color == active else ''}")


def deploy() -> None:
    """Installe la nouvelle version sur la copie qui attend, puis bascule."""
    target = other(active_color())
    print(f"Installation sur api-{target}...")
    compose("up", "-d", "--build", "--no-deps", "--force-recreate", f"api-{target}")
    check(target)
    switch(target)
    print(f"api-{target} est active. api-{other(target)} reste prête pour un retour.")


def rollback() -> None:
    """Revient à l'autre copie, si elle fonctionne encore."""
    target = other(active_color())
    check(target, timeout=10)
    switch(target)
    print(f"Retour effectué : api-{target} est active.")


def main(argv: list[str] | None = None) -> None:
    """Point d'entrée en ligne de commande."""
    commands = {"status": status, "deploy": deploy, "rollback": rollback}
    parser = argparse.ArgumentParser(description="Déploiement Blue/Green de l'API")
    parser.add_argument("command", choices=commands)
    args = parser.parse_args(argv)
    try:
        commands[args.command]()
    except DeploymentError as error:
        raise SystemExit(f"Erreur : {error}") from error


if __name__ == "__main__":
    main()
