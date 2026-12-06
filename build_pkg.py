#!/usr/bin/env python3
"""Build the .deb, .eopkg and .rpm packages for unsloth-manager-qt.

No external tooling beyond dpkg-deb (for the .deb); the .eopkg is written
directly (zip: metadata.xml + files.xml + install.tar.xz) so we control the
PISI metadata (license, homepage, history) exactly, and the .rpm is written
directly too (lead + signature header + header + cpio.gz payload) so building
needs no rpmbuild/rpm toolchain on the build host.

Run AFTER `cargo build --release`. Outputs into dist/.
"""
import gzip
import hashlib
import io
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import time
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
NAME = "unsloth-manager-qt"
APPID = "fr.julien68.UnslothStudioManager"
VERSION = "0.1.11"
DEB_REV = "7"
EOPKG_RELEASE = 12          # > previous published (10 for 0.1.9) so `eopkg up` upgrades
RPM_RELEASE = "1"
ARCH_DEB = "amd64"
ARCH_EOPKG = "x86_64"
ARCH_RPM = "x86_64"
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
            f"  * {VERSION}: RPM package added alongside the .deb and .eopkg;\n"
            f"    model filter field + last-updated dates in the model lists.\n\n"
            f" -- {MAINTAINER}  Sun, 06 Dec 2026 12:00:00 +0100\n"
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
                <Date>2026-12-06</Date>
                <Version>{VERSION}</Version>
                <Comment>Add an RPM package for Fedora/RHEL and openSUSE alongside the .deb and .eopkg. Model filter field (name, id or quantization, live filtering) and last-updated dates in the available-models and safetensors cache lists.</Comment>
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


# --------------------------------------------------------------------------- #
# RPM (.rpm is a binary format: lead + signature header + header + cpio.gz)    #
# --------------------------------------------------------------------------- #
# RPM header value types (rpm's rpmtag.h).
_RPM_INT16, _RPM_INT32 = 3, 4
_RPM_STRING, _RPM_BIN, _RPM_STRING_ARRAY, _RPM_I18NSTRING = 6, 7, 8, 9

# Dependency sense flags.
_RPM_SENSE_GREATER, _RPM_SENSE_EQUAL = 0x04, 0x08
_RPM_SENSE_GE = _RPM_SENSE_GREATER | _RPM_SENSE_EQUAL

RPM_MTIME = 1732838400              # fixed timestamp for reproducibility
RPM_FILEDIGEST_ALGO = 8             # SHA256 (PGPHASHALGO_SHA256)
# Fedora/RHEL ship the Qt6 base module as qt6-qtbase-gui, openSUSE as
# libQt6Widgets6 — a rich dependency covers both families.
RPM_QT_REQUIRE = "(qt6-qtbase-gui >= 6.2 or libQt6Widgets6)"


def _pad(n, align):
    return (-n) % align


def _rpm_header(entries, region_tag):
    """Serialise one RPM header (magic + index + data store).

    entries: [(tag, type, value)] of the real tags. rpm wraps every header in
    an "immutable region": the first index entry is `region_tag` (63 for the
    main header, 62 for the signature header), pointing at a 16-byte trailer
    that ends the store and encodes the region size in entries. rpm rejects a
    package whose header lacks it (hdrblobVerifyRegion in lib/header.c).
    """
    store = bytearray()
    index = []
    for tag, typ, value in sorted(entries, key=lambda e: e[0]):
        if typ == _RPM_INT16:
            store += b"\0" * _pad(len(store), 2)
            off = len(store)
            vals = value if isinstance(value, list) else [value]
            for v in vals:
                store += struct.pack(">H", v)
            index.append((tag, typ, off, len(vals)))
        elif typ == _RPM_INT32:
            store += b"\0" * _pad(len(store), 4)
            off = len(store)
            vals = value if isinstance(value, list) else [value]
            for v in vals:
                store += struct.pack(">I", v & 0xFFFFFFFF)
            index.append((tag, typ, off, len(vals)))
        elif typ == _RPM_BIN:
            off = len(store)
            store += value
            index.append((tag, typ, off, len(value)))
        elif typ in (_RPM_STRING, _RPM_I18NSTRING):
            off = len(store)
            store += value.encode() + b"\0"
            index.append((tag, typ, off, 1))
        elif typ == _RPM_STRING_ARRAY:
            off = len(store)
            for s in value:
                store += s.encode() + b"\0"
            index.append((tag, typ, off, len(value)))
        else:
            raise ValueError(f"unsupported rpm header type {typ}")

    nindex = len(index) + 1                       # + the region entry itself
    trailer_off = len(store)
    store += struct.pack(">IIiI", region_tag, _RPM_BIN, -nindex * 16, 16)
    index.insert(0, (region_tag, _RPM_BIN, trailer_off, 16))

    head = (b"\x8e\xad\xe8\x01" + b"\0\0\0\0"
            + struct.pack(">II", nindex, len(store)))
    idx = b"".join(struct.pack(">IIII", *e) for e in index)
    return head + idx + bytes(store)


def _cpio_newc(entries):
    """Build a `newc` cpio archive; entries: [(path, mode, data)]."""
    out = bytearray()
    for ino, (path, mode, data) in enumerate(entries, start=1):
        name = path.encode() + b"\0"
        fields = (ino, mode, 0, 0, 1, RPM_MTIME, len(data), 0, 0, 0, 0, len(name), 0)
        out += b"070701" + b"".join(b"%08X" % (f & 0xFFFFFFFF) for f in fields)
        out += name
        out += b"\0" * _pad(110 + len(name), 4)
        out += data
        out += b"\0" * _pad(len(data), 4)
    trailer = b"TRAILER!!!\0"
    fields = (0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, len(trailer), 0)
    out += b"070701" + b"".join(b"%08X" % (f & 0xFFFFFFFF) for f in fields)
    out += trailer
    out += b"\0" * _pad(110 + len(trailer), 4)
    return bytes(out)


def _rpm_entries(files):
    """File list as (dirname, basename, mode, data, is_dir), dirs first.

    Paths are absolute: rpm stores each file as a basename plus an index into
    DIRNAMES, and DIRNAMES entries must be absolute and end with '/'.
    """
    dirs = set()
    for dest in files:
        parts = dest.split("/")
        for i in range(1, len(parts)):
            dirs.add("/" + "/".join(parts[:i]) + "/")

    out = []
    for d in sorted(dirs):
        parent, _, base = d[:-1].rpartition("/")
        out.append((parent + "/", base, 0o040755, b"", True))
    for dest, (src, mode, _t) in sorted(files.items()):
        data = open(src, "rb").read()
        dirname, base = ("/" + dest).rsplit("/", 1)
        out.append((dirname + "/", base, 0o100000 | mode, data, False))
    return out


def build_rpm(files):
    entries = _rpm_entries(files)

    payload_files = [
        ("." + dirname + base, mode, data)
        for dirname, base, mode, data, _d in entries
    ]
    cpio = _cpio_newc(payload_files)
    payload = gzip.compress(cpio, 9)
    installed_size = sum(len(data) for _d, _b, _m, data, _is_dir in entries)

    dirnames = sorted({dirname for dirname, _b, _m, _d, _x in entries})
    dirindex = {d: i for i, d in enumerate(dirnames)}

    header = [
        (100, _RPM_STRING_ARRAY, ["C"]),          # HEADER_I18NTABLE
        (1000, _RPM_STRING, NAME),
        (1001, _RPM_STRING, VERSION),
        (1002, _RPM_STRING, RPM_RELEASE),
        (1004, _RPM_I18NSTRING, SUMMARY),
        (1005, _RPM_I18NSTRING, DESCRIPTION),
        (1006, _RPM_INT32, int(time.time())),
        (1007, _RPM_STRING, "linuxon-build"),
        (1009, _RPM_INT32, installed_size),
        (1014, _RPM_STRING, "GPL-3.0-or-later"),
        (1015, _RPM_STRING, "Julien <julien@depoa.julien68.fr>"),
        (1016, _RPM_I18NSTRING, "Applications/Development"),
        (1020, _RPM_STRING, HOMEPAGE),
        (1021, _RPM_STRING, "linux"),
        (1022, _RPM_STRING, ARCH_RPM),
        (1044, _RPM_STRING, f"{NAME}-{VERSION}-{RPM_RELEASE}.src.rpm"),
        (1064, _RPM_STRING, "4.20.1"),
        (1122, _RPM_STRING, ""),                  # OPTFLAGS
        (5062, _RPM_STRING, "utf-8"),             # ENCODING
        # ---- self-provides (rpm would derive them, be explicit) -------------
        (1047, _RPM_STRING_ARRAY, [NAME, f"{NAME}({ARCH_RPM})"]),
        (1112, _RPM_INT32, [_RPM_SENSE_EQUAL, _RPM_SENSE_EQUAL]),
        (1113, _RPM_STRING_ARRAY, [f"{VERSION}-{RPM_RELEASE}"] * 2),
        # ---- dependencies (rich dep: no version, no sense flags) -------------
        (1048, _RPM_INT32, [0, 0x02 | _RPM_SENSE_EQUAL,
                            0x02 | _RPM_SENSE_EQUAL]),
        (1049, _RPM_STRING_ARRAY, [
            RPM_QT_REQUIRE,
            "rpmlib(CompressedFileNames)", "rpmlib(FileDigests)",
        ]),
        (1050, _RPM_STRING_ARRAY, ["", "3.0.4-1", "4.6.0-1"]),
        # ---- payload / files ------------------------------------------------
        (5011, _RPM_INT32, RPM_FILEDIGEST_ALGO),
        (5092, _RPM_STRING_ARRAY, [hashlib.sha256(payload).hexdigest()]),
        (5093, _RPM_INT32, RPM_FILEDIGEST_ALGO),
        (5097, _RPM_STRING_ARRAY, [hashlib.sha256(cpio).hexdigest()]),
        (1028, _RPM_INT32, [len(e[3]) for e in entries]),        # FILESIZES
        (1030, _RPM_INT16, [e[2] for e in entries]),
        (1031, _RPM_INT32, [0] * len(entries)),
        (1032, _RPM_INT32, [0] * len(entries)),
        (1033, _RPM_INT16, [0] * len(entries)),
        (1034, _RPM_INT32, [RPM_MTIME] * len(entries)),
        (1035, _RPM_STRING_ARRAY, [
            "" if is_dir else hashlib.sha256(data).hexdigest()
            for _d, _b, _m, data, is_dir in entries
        ]),
        (1036, _RPM_STRING_ARRAY, [""] * len(entries)),
        (1037, _RPM_INT32, [0] * len(entries)),
        (1039, _RPM_STRING_ARRAY, ["root"] * len(entries)),
        (1040, _RPM_STRING_ARRAY, ["root"] * len(entries)),
        (1045, _RPM_INT32, [0xFFFFFFFF] * len(entries)),
        (1095, _RPM_INT32, [0] * len(entries)),                  # FILEDEVICES
        (1096, _RPM_INT32, list(range(1, len(entries) + 1))),    # FILEINODES
        (1116, _RPM_INT32, [dirindex[e[0]] for e in entries]),
        (1117, _RPM_STRING_ARRAY, [e[1] for e in entries]),
        (1118, _RPM_STRING_ARRAY, dirnames),
        (1124, _RPM_STRING, "cpio"),
        (1125, _RPM_STRING, "gzip"),
        (1126, _RPM_STRING, "9"),
        (1132, _RPM_STRING, f"{ARCH_RPM}-linux"),
    ]
    main_header = _rpm_header(header, 63)          # HEADER_IMMUTABLE

    # ---- signature header ---------------------------------------------------
    signed = main_header + payload
    signature = _rpm_header([
        (269, _RPM_STRING, hashlib.sha1(main_header).hexdigest()),
        (273, _RPM_STRING, hashlib.sha256(main_header).hexdigest()),
        (1000, _RPM_INT32, len(signed)),                       # size
        (1004, _RPM_BIN, hashlib.md5(signed).digest()),         # md5
        (1007, _RPM_INT32, len(cpio)),                          # payload size
        (1008, _RPM_BIN, b"\0" * 4128),        # space reserved for a signature
    ], 62)                                          # HEADER_SIGNATURES
    signature += b"\0" * _pad(len(signature), 8)

    lead = (
        b"\xed\xab\xee\xdb"          # magic
        + b"\x03\x00"                # major, minor
        + struct.pack(">H", 0)       # type: binary
        + struct.pack(">H", 1)       # archnum (x86_64)
        + f"{NAME}-{VERSION}-{RPM_RELEASE}".encode()[:65].ljust(66, b"\0")
        + struct.pack(">H", 1)       # osnum: linux
        + struct.pack(">H", 5)       # signature type: header-style
        + b"\0" * 16                 # reserved
    )
    out_rpm = os.path.join(DIST, f"{NAME}-{VERSION}-{RPM_RELEASE}.{ARCH_RPM}.rpm")
    with open(out_rpm, "wb") as f:
        f.write(lead + signature + signed)
    return out_rpm, installed_size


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
    rpm, rpm_inst = build_rpm(files)
    print(f"binary : {BIN} ({os.path.getsize(BIN)} B)")
    print(f"deb    : {deb} ({os.path.getsize(deb)} B)")
    print(f"eopkg  : {eopkg} ({os.path.getsize(eopkg)} B, installed {inst} B)")
    print(f"rpm    : {rpm} ({os.path.getsize(rpm)} B, installed {rpm_inst} B)")


if __name__ == "__main__":
    main()
