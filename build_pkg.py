#!/usr/bin/env python3
"""Build the .deb and .eopkg packages for unsloth-manager-qt.

No external tooling beyond dpkg-deb (for the .deb); the .eopkg is written
directly (zip: metadata.xml + files.xml + install.tar.xz) so we control the
PISI metadata (license, homepage, history) exactly.

Run AFTER `cargo build --release`. Outputs into dist/.
"""
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
NAME = "unsloth-manager-qt"
APPID = "fr.julien68.UnslothStudioManager"
VERSION = "0.1.10"
DEB_REV = "7"
EOPKG_RELEASE = 11          # > previous published (10) so `eopkg up` upgrades
ARCH_DEB = "amd64"
ARCH_EOPKG = "x86_64"
MAINTAINER = "Julien <julien@depoa.julien68.fr>"
HOMEPAGE = "https://depoa.julien68.fr/Linuxon/unsloth-manager-qt"
SUMMARY = "Qt6 GUI for managing Unsloth Studio models, VRAM/RAM, and model context"
DESCRIPTION = (
    "Unsloth Studio Manager is a graphical tool to manage an Unsloth Studio "
    "server: list available models, monitor GPU/CPU/RAM usage, load and unload "
    "models, and check/install GGUF model updates."
)

BIN = os.path.join(ROOT, "target", "release", NAME)
DIST = os.path.join(ROOT, "dist")

# Payload: destination path inside the package -> (source path, mode, pisi type)
def payload():
    lic = os.path.join(ROOT, "LICENSE")
    files = {
        f"usr/bin/{NAME}": (BIN, 0o755, "executable"),
        f"usr/share/applications/{NAME}.desktop": (
            os.path.join(ROOT, f"{NAME}.desktop"), 0o644, "data"),
        f"usr/share/metainfo/{APPID}.metainfo.xml": (
            os.path.join(ROOT, f"{APPID}.metainfo.xml"), 0o644, "data"),
        f"usr/share/licenses/{NAME}/LICENSE": (lic, 0o644, "data"),
        # Loose icon for the desktop entry / task switcher.
        f"usr/share/pixmaps/{APPID}.png": (os.path.join(ROOT, "icons", f"{APPID}-256.png"), 0o644, "data"),
    }
    # hicolor theme PNGs (24..256) so AppStream/Discover and shells find it.
    for px in (24, 32, 48, 64, 128, 256):
        files[f"usr/share/icons/hicolor/{px}x{px}/apps/{APPID}.png"] = (
            os.path.join(ROOT, "icons", f"{APPID}-{px}.png"), 0o644, "data")
    return files


def deb_depends():
    deps = []
    with open(os.path.join(ROOT, "dependencies.txt")) as f:
        for line in f:
            line = line.strip()
            if line:
                deps.append(line)
    return ", ".join(deps)


def build_deb(files):
    stage = os.path.join(DIST, "deb-root")
    shutil.rmtree(stage, ignore_errors=True)
    for dest, (src, mode, _t) in files.items():
        out = os.path.join(stage, dest)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        shutil.copy2(src, out)
        os.chmod(out, mode)
    debian = os.path.join(stage, "DEBIAN")
    os.makedirs(debian, exist_ok=True)
    control = (
        f"Package: {NAME}\n"
        f"Version: {VERSION}-{DEB_REV}\n"
        "Section: utils\n"
        "Priority: optional\n"
        f"Architecture: {ARCH_DEB}\n"
        f"Depends: {deb_depends()}\n"
        f"Maintainer: {MAINTAINER}\n"
        f"Homepage: {HOMEPAGE}\n"
        f"Description: {SUMMARY}\n"
        " " + "\n ".join(_wrap(DESCRIPTION)) + "\n"
    )
    with open(os.path.join(debian, "control"), "w") as f:
        f.write(control)
    # Debian changelog (optional but keeps dpkg-deb quiet)
    with open(os.path.join(debian, "changelog"), "w") as f:
        f.write(
            f"{NAME} ({VERSION}-{DEB_REV}) unstable; urgency=medium\n\n"
            f"  * {VERSION}: model filter field + last-updated dates in the model lists.\n\n"
            f" -- {MAINTAINER}  Sat, 05 Dec 2026 00:30:00 +0100\n"
        )
    out_deb = os.path.join(DIST, f"{NAME}_{VERSION}-{DEB_REV}_{ARCH_DEB}.deb")
    subprocess.run(
        ["dpkg-deb", "--root-owner-group", "--build", stage, out_deb],
        check=True,
    )
    return out_deb


def _wrap(text, width=70):
    words, line, lines = text.split(), "", []
    for w in words:
        if len(line) + len(w) + 1 > width:
            lines.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    if line:
        lines.append(line)
    return lines


def build_eopkg(files):
    installed_size = sum(os.path.getsize(src) for src, _m, _t in files.values())

    # ---- install.tar.xz -----------------------------------------------------
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:xz") as tar:
        for dest, (src, mode, _t) in sorted(files.items()):
            data = open(src, "rb").read()
            info = tarfile.TarInfo(dest)
            info.size = len(data)
            info.mode = mode
            info.uid = 0
            info.gid = 0
            info.uname = "root"
            info.gname = "root"
            info.mtime = 1732838400  # fixed timestamp for reproducibility
            tar.addfile(info, io.BytesIO(data))
    tar_bytes = tar_buf.getvalue()

    # ---- files.xml ----------------------------------------------------------
    parts = ["<Files>"]
    for dest, (src, mode, ftype) in sorted(files.items()):
        data = open(src, "rb").read()
        h = hashlib.sha1(data).hexdigest()
        parts.append(
            "  <File>\n"
            f"    <Path>{dest}</Path>\n"
            f"    <Type>{ftype}</Type>\n"
            f"    <Size>{len(data)}</Size>\n"
            "    <Uid>0</Uid>\n"
            "    <Gid>0</Gid>\n"
            f"    <Mode>{mode:04o}</Mode>\n"
            f"    <Hash>{h}</Hash>\n"
            "  </File>"
        )
    parts.append("</Files>")
    files_xml = "\n".join(parts) + "\n"

    # ---- metadata.xml -------------------------------------------------------
    metadata_xml = f"""<PISI>
    <Source>
        <Name>{NAME}</Name>
        <Homepage>{HOMEPAGE}</Homepage>
        <Packager>
            <Name>Julien</Name>
            <Email>julien@depoa.julien68.fr</Email>
        </Packager>
    </Source>
    <Package>
        <Name>{NAME}</Name>
        <Summary xml:lang="en">{SUMMARY}</Summary>
        <Description xml:lang="en">{SUMMARY}
{DESCRIPTION}</Description>
        <PartOf>utils</PartOf>
        <License>GPL-3.0-or-later</License>

        <History>
            <Update release="{EOPKG_RELEASE}">
                <Date>2026-12-05</Date>
                <Version>{VERSION}</Version>
                <Comment>Model filter field (name, id or quantization, live filtering) and last-updated dates in the available-models and safetensors cache lists.</Comment>
                <Name>Julien</Name>
                <Email>julien@depoa.julien68.fr</Email>
            </Update>
            <Update release="10">
                <Date>2026-12-01</Date>
                <Version>0.1.9</Version>
                <Comment>Remove the Fine-tuning + Chat tab: the app now exposes only the Gestion and Moniteur tabs.</Comment>
                <Name>Julien</Name>
                <Email>julien@depoa.julien68.fr</Email>
            </Update>
            <Update release="1">
                <Date>2026-11-28</Date>
                <Version>0.1.0</Version>
                <Comment>Initial release.</Comment>
                <Name>Julien</Name>
                <Email>julien@depoa.julien68.fr</Email>
            </Update>
        </History>
        <BuildHost>solus-local</BuildHost>
        <Distribution>Solus</Distribution>
        <DistributionRelease>1</DistributionRelease>
        <Architecture>{ARCH_EOPKG}</Architecture>
        <InstalledSize>{installed_size}</InstalledSize>
        <PackageFormat>1.2</PackageFormat>
        <Source>
            <Name>{NAME}</Name>
            <Homepage>{HOMEPAGE}</Homepage>
            <Packager>
                <Name>Julien</Name>
                <Email>julien@depoa.julien68.fr</Email>
            </Packager>
        </Source>
    </Package>
</PISI>
"""

    out_eopkg = os.path.join(
        DIST, f"{NAME}-{VERSION}-{EOPKG_RELEASE}-{ARCH_EOPKG}.eopkg")
    with zipfile.ZipFile(out_eopkg, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("metadata.xml", metadata_xml)
        z.writestr("files.xml", files_xml)
        z.writestr("install.tar.xz", tar_bytes)
    return out_eopkg, installed_size


def main():
    if not os.path.exists(BIN):
        sys.exit(f"missing release binary: {BIN} — run `cargo build --release` first")
    os.makedirs(DIST, exist_ok=True)
    files = payload()
    for dest, (src, _m, _t) in files.items():
        if not os.path.exists(src):
            sys.exit(f"missing payload source: {src} (dest {dest})")

    deb = build_deb(files)
    eopkg, inst = build_eopkg(files)
    print(f"binary : {BIN} ({os.path.getsize(BIN)} B)")
    print(f"deb    : {deb} ({os.path.getsize(deb)} B)")
    print(f"eopkg  : {eopkg} ({os.path.getsize(eopkg)} B, installed {inst} B)")


if __name__ == "__main__":
    main()
