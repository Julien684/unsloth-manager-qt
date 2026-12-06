# Unsloth Studio Manager

Qt6 GUI for managing an Unsloth Studio server: list models, monitor VRAM/RAM, load/unload models, and check/install GGUF model updates.

Same architecture as [ollama-manager-qt](https://depoa.julien68.fr/Linuxon/ollama-manager-qt) — Rust 2021 + qtrs (Qt6 bindings) + ureq HTTP client.

## Features

- **Gestion** — server config, model list with a live filter field (name, id or quantization) and last-updated dates, loaded models, load/unload buttons, model update check/install (GGUF) and safetensors re-download
- **Moniteur** — grouped cards: hardware, active-model GPU vs CPU split (CPU-overflow warning), context state & KV cache, context-usage bar, sampling "tops", last-request token usage

## Install

Prebuilt packages are attached to the [`v0.1.11` release](https://depoa.julien68.fr/Linuxon/unsloth-manager-qt/releases/tag/v0.1.11).

```bash
# Solus
curl -L https://depoa.julien68.fr/Linuxon/unsloth-manager-qt/releases/download/v0.1.11/unsloth-manager-qt-0.1.11-12-x86_64.eopkg -o unsloth-manager-qt.eopkg && sudo eopkg install ./unsloth-manager-qt.eopkg

# Debian / Ubuntu
curl -L https://depoa.julien68.fr/Linuxon/unsloth-manager-qt/releases/download/v0.1.11/unsloth-manager-qt_0.1.11-7_amd64.deb -o unsloth-manager-qt.deb && sudo dpkg -i unsloth-manager-qt.deb

# Fedora / RHEL / openSUSE
curl -L https://depoa.julien68.fr/Linuxon/unsloth-manager-qt/releases/download/v0.1.11/unsloth-manager-qt-0.1.11-1.x86_64.rpm -o unsloth-manager-qt.rpm && sudo dnf install ./unsloth-manager-qt.rpm   # zypper install --allow-unsigned-rpm ./unsloth-manager-qt.rpm

# Standalone binary
curl -L https://depoa.julien68.fr/Linuxon/unsloth-manager-qt/releases/download/v0.1.11/unsloth-manager-qt -o unsloth-manager-qt && chmod +x unsloth-manager-qt
```

The RPM requires Qt6 base (`qt6-qtbase-gui` on Fedora/RHEL, `libQt6Widgets6` on openSUSE) and is unsigned — `dnf` asks for confirmation, `zypper` needs `--allow-unsigned-rpm`.

## Config

First run: the **Gestion** tab has an editable **server address** field plus an optional API key. Fill it in, click **Enregistrer** — the change is applied live (no restart) and saved to `~/.config/unsloth-manager-qt/config.ini`. Use **Tester** to check the connection.

## Development

```bash
cargo build --release
```

## License

GPLv3 — see `LICENSE` for the full text.
