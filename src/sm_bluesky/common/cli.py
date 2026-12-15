from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import click

from sm_bluesky import __version__

if TYPE_CHECKING:
    from blueapi.config import ApplicationConfig

DEFAULT_CACHE_DIR = "~/.sm-bluesky"


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, "-v", "--version", prog_name="sm-bluesky")
def cli():
    """sm-bluesky CLI"""
    pass


def main(args: Sequence[str] | None = None) -> None:
    """Argument parser for the CLI."""
    if args is not None:
        cli(args)
    else:
        cli()


@cli.group()
def start():
    """Start an instrument server"""
    pass


@cli.command()
def install_completion():
    """Install tab completion for your shell (bash/zsh)."""
    shell = os.environ.get("SHELL", "")

    if "zsh" in shell:
        profile_path = Path.home() / ".zshrc"
        command = 'eval "$(_SM_BLUESKY_COMPLETE=zsh_source sm-bluesky)"'
    elif "bash" in shell:
        profile_path = Path.home() / ".bashrc"
        command = 'eval "$(_SM_BLUESKY_COMPLETE=bash_source sm-bluesky)"'
    else:
        click.echo("Unsupported shell. Please configure manually.")
        return
    if profile_path.exists():
        content = profile_path.read_text()
        if command in content:
            click.echo("Tab completion is already installed!")
            return
    with profile_path.open("a") as f:
        f.write(f"\n# sm-bluesky tab completion\n{command}\n")

    click.echo(f"✅ Tab completion installed in {profile_path}!")
    click.echo("Please restart your terminal (or open a new tab) to use it.")


@start.command(
    name="sh_pulse_generator",
    help="Start an sh_pulse_generator instrument server",
    epilog=(
        "\b\n"
        "Example usage:\n"
        "\tsm-bluesky start sh_pulse_generator --usb-port COM4"
        " --host 192.168.1.88 --port 7891"
    ),
)
@click.option("--host", type=str, default="0.0.0.0", help="Binding host IP")
@click.option("--port", type=int, default=7891, help="TCP Port")
@click.option("--ipv6", is_flag=True, default=False, help="Enable IPv6 support")
@click.option("--usb-port", type=str, default="COM4", help="Serial USB COM port")
@click.option("--baud-rate", type=int, default=9600, help="Serial Baud rate")
@click.option("--timeout", type=float, default=1.0, help="Serial timeout duration")
@click.option(
    "--max-pulse-delay", type=int, default=1024, help="Max pulse delay configuration"
)
def start_sh_pulse_generator(
    host: str,
    port: int,
    ipv6: bool,
    usb_port: str,
    baud_rate: int,
    timeout: float,
    max_pulse_delay: int,
):
    """Start ShanghaiTech pulse generator server."""
    from sm_bluesky.common.servers import GeneratorServerShanghaiTech

    print(f"🚀 Initializing ShanghaiTech Generator on {usb_port}...")
    server = GeneratorServerShanghaiTech(
        host=host,
        port=port,
        ipv6=ipv6,
        usb_port=usb_port,
        baud_rate=baud_rate,
        timeout=timeout,
        max_pulse_delay=max_pulse_delay,
    )
    try:
        server.start()
    except KeyboardInterrupt:
        print("\nStopping server ...")
        server.shutdown()


@start.command(
    name="zurich_lockin_amplifier",
    help="Start a Zurich Instruments HF2 lockin amplifier server",
    epilog=(
        "\b\n"
        "Example usage:\n"
        "\tsm-bluesky start zurich_lockin_amplifier --hf2-ip 172.23.110.84 --port 7891"
    ),
)
@click.option("--host", type=str, default="0.0.0.0", help="Binding host IP")
@click.option("--port", type=int, default=7891, help="TCP Port")
@click.option("--hf2-ip", type=str, default="172.23.110.84", help="HF2 Data Server IP")
@click.option("--hf2-port", type=int, default=8004, help="HF2 Data Server Port")
@click.option("--api-level", type=int, default=6, help="ziDAQ API Level")
@click.option("--device-id", type=str, default="dev4206", help="HF2 Device ID")
def start_zurich_lockin_amplifier(
    host: str,
    port: int,
    hf2_ip: str,
    hf2_port: int,
    api_level: int,
    device_id: str,
):
    """Start Zurich Lockin Amplifier server."""
    from sm_bluesky.common.servers import HF2Server

    print(
        f"🚀 Initializing Zurich HF2 Server for {device_id} at {hf2_ip}:{hf2_port}..."
    )
    server = HF2Server(
        host=host,
        port=port,
        hf2_ip=hf2_ip,
        hf2_port=hf2_port,
        api_level=api_level,  # type: ignore
        device_id=device_id,
    )
    try:
        server.start()
    except KeyboardInterrupt:
        print("\nStopping server ...")
        server.shutdown()


@start.command(
    name="blueapi",
    help="Start a BlueAPI server using a configuration file",
)
@click.option(
    "-c",
    "--config",
    type=click.Path(path_type=Path),
    required=True,
    help="Path to BlueAPI YAML config file.",
)
def start_blueapi(config: Path):
    """Start a BlueAPI server."""
    import subprocess
    import sys

    print(f"🚀 Starting BlueAPI server with config: {config}")
    try:
        subprocess.run(
            [sys.executable, "-m", "blueapi", "--config", str(config), "serve"],
            check=True,
        )
    except KeyboardInterrupt:
        print("\nStopping BlueAPI server ...")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ BlueAPI server exited with error code {e.returncode}")
        sys.exit(e.returncode)


@cli.command()
@click.argument("payload", type=str)
@click.option("--host", type=str, default="127.0.0.1", help="Target server IP")
@click.option("--port", type=int, default=7891, help="Target server TCP port")
@click.option("--timeout", type=float, default=2.0, help="Socket timeout")
def send(payload: str, host: str = "127.0.0.1", port: int = 7891, timeout: float = 2.0):
    from sm_bluesky.common.clients import InstrumentClient

    print(f"Sending command:{payload} to {host}:" + f"{port}")
    try:
        parts = payload.split()
        if not parts:
            raise ValueError("Payload cannot be empty")

        command = parts[0]
        arguments = parts[1:]
        client = InstrumentClient(
            host=host,
            port=port,
            timeout=timeout,
        )

        result = client.send_payload(command, *arguments)
        print(f"✅ SUCCESS: {result}" if result else "✅ SUCCESS")
    except Exception as err:
        print(f"\u274c FAILED: {err}")


@cli.command(
    name="client",
    help="Launch an interactive IPython BlueAPI client session",
    epilog=(
        "\b\n"
        "Example usages:\n"
        "  sm-bluesky client -b p99 -s cm44186-1\n"
        "  sm-bluesky client -c /path/config.yaml -s cm44186-1\n"
        "  sm-bluesky client -b p99 --cache-dir /path/to/cache\n"
    ),
)
@click.option(
    "-b", "--beamline", type=str, default=None, help="Target beamline name (e.g., iXX)."
)
@click.option(
    "-c",
    "--config",
    type=click.Path(path_type=Path),
    default=None,
    help="Path to BlueAPI YAML config file.",
)
@click.option(
    "-s",
    "--session",
    type=str,
    default=None,
    help="Pre-assign the active instrument session (e.g. cm44186-1).",
)
@click.option(
    "-d",
    "--dummy",
    is_flag=True,
    help="Automatically set the active instrument session to 'dummy'.",
)
@click.option(
    "-cd",
    "--cache-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=DEFAULT_CACHE_DIR,
    show_default=True,
    help="Directory for the session and scan cache.",
)
def blueapi_client(
    beamline: str | None,
    config: Path | None,
    session: str | None,
    dummy: bool,
    cache_dir: Path,
) -> None:
    """Launch an interactive IPython BlueAPI client session."""
    if not beamline and not config:
        click.echo(click.get_current_context().get_help())

        click.echo(
            "Error: Please provide either a beamline name (-b) or a config file (-c).\n"
        )
        return

    from sm_bluesky.common.clients.blueapi_session import BlueAPISession

    app_config = load_config(
        config_path=config,
        beamline=beamline,
    )

    cache_dir = Path(os.path.expanduser(str(cache_dir)))
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise click.BadParameter(
            f"Could not create cache directory {cache_dir}: {e}",
            param_hint="--cache-dir",
        ) from e
    session_config_path = cache_dir / "session_config.json"

    if dummy:
        session = "dummy"

    if session:
        try:
            with open(session_config_path, "w") as f:
                json.dump({"last_session": session}, f)
        except Exception as e:
            click.echo(f"Warning: Could not save session cache: {e}")
    else:
        if session_config_path.exists():
            try:
                with open(session_config_path) as f:
                    config_data = json.load(f)
                    session = config_data.get("last_session")
                    if session:
                        click.echo(f"Restoring last used session: {session}")
            except Exception as e:
                click.echo(f"Warning: Could not read session cache: {e}")

    bs_session = BlueAPISession(
        config=app_config,
        instrument_session=session,
        cache_dir=cache_dir,
    )
    bs_session.start_shell()


def load_config(
    config_path: Path | None = None,
    beamline: str | None = None,
) -> ApplicationConfig:
    """Load configuration from file orCLI beamline flag"""
    from blueapi.config import (
        ApplicationConfig,
        ConfigLoader,
        HttpUrl,
        RestConfig,
        StompConfig,
        TcpUrl,
    )

    if config_path is not None:
        print(f"Loading configuration from file: {config_path}")
        loader = ConfigLoader(ApplicationConfig)
        loader.use_values_from_yaml(config_path)
        return loader.load()

    target_beamline = beamline

    if not target_beamline:
        raise ValueError(
            "No beamline specified. Please provide either:\n"
            "  --beamline / -b <beamline_name>\n"
            "  --config / -c <path_to_yaml>\n"
        )

    print(f"Connecting using default config for beamline: {target_beamline}")

    return ApplicationConfig(
        api=RestConfig(url=HttpUrl(f"https://{target_beamline}-blueapi.diamond.ac.uk")),
        stomp=StompConfig(
            enabled=True,
            url=TcpUrl(f"tcp://{target_beamline}-rabbitmq-daq.diamond.ac.uk:61613"),
        ),
    )
