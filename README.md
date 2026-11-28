# Unsloth Studio Manager

Qt6 GUI for managing an Unsloth Studio server: list models, monitor VRAM/RAM, load/unload models, launch fine-tuning runs, chat via OpenAI-compatible API.

Same architecture as [ollama-manager-qt](https://depoa.julien68.fr/Linuxon/ollama-manager-qt) — Rust 2021 + qtrs (Qt6 bindings) + ureq HTTP client.

## Features

- **Gestion** — server config, model list, loaded models
- **Moniteur** — GPU/CPU/RAM hardware info, load progress
- **Fine-tuning** — job management + OpenAI-compatible chat

## Install

```bash
# Solus (unreleased)
sudo eopkg it unsloth-manager-qt

# Debian / Ubuntu
curl -L https://depoa.julien68.fr/Linuxon/unsloth-manager-qt/releases/download/v0.1.0/unsloth-manager-qt-0.1.0-1-x86_64.deb -o unsloth-manager-qt.deb && sudo dpkg -i unsloth-manager-qt.deb
```

## Config

First run: set your Unsloth Studio URL in `⚙ Config serveur` (default `http://192.168.122.1:18054`). The config is saved to `~/.config/unsloth-manager-qt/config.ini`.

## Development

```bash
cargo build --release
```

## License

GPLv3 — see `LICENSE` for the full text.
