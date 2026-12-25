#!/bin/bash
# Builds pg_calipers for one Postgres and packs it: a Debian package, and a tar file with an install script for other Linux systems.
#
#   packaging/build.sh PG_CONFIG OUTDIR
#
# It needs cargo, cargo-pgrx 0.20.1 and the server headers of that Postgres. The library runs with the C library of the machine
# that builds it and with every newer one, so build on the oldest system you serve. (.github/workflows/packages.yml uses Debian 12.)
# BUILT=DIR packs what `cargo pgrx package --out-dir DIR` made before.
set -euo pipefail
cd "$(dirname "$0")/.."
config=$(command -v "$1") out=$(realpath -m "$2")
major=$("$config" --version | sed -E 's/^PostgreSQL ([0-9]+).*/\1/')
version=$(sed -nE 's/^version = "(.*)"/\1/p' Cargo.toml | head -1)
machine=$(uname -m)
case $machine in x86_64) arch=amd64 ;; aarch64) arch=arm64 ;; *) echo "pg_calipers is not tested on $machine" >&2; exit 1 ;; esac
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$out"

built=${BUILT:-$work/built}
[ -n "${BUILT:-}" ] || cargo pgrx package --pg-config "$config" --no-default-features --features "pg$major" --out-dir "$built"
so=$(find "$built" -name pg_calipers.so) ext=$(dirname "$(find "$built" -name pg_calipers.control)")
# the oldest C library that has every function the library needs
libc=$(objdump -T "$so" | grep -oE 'GLIBC_[0-9.]+' | sort -uV | tail -1 | cut -d_ -f2)

# the Debian package, for the Postgres packages of apt.postgresql.org, Debian and Ubuntu (and the official Docker image)
name=postgresql-$major-pg-calipers deb=$work/deb
install -D -m 755 "$so" "$deb/usr/lib/postgresql/$major/lib/pg_calipers.so"
install -d "$deb/usr/share/postgresql/$major/extension" "$deb/usr/share/doc/$name" "$deb/DEBIAN"
install -m 644 "$ext"/pg_calipers* "$deb/usr/share/postgresql/$major/extension/"
install -m 644 LICENSE-MIT LICENSE-APACHE "$deb/usr/share/doc/$name/"
cat > "$deb/DEBIAN/control" <<CONTROL
Package: $name
Version: $version
Architecture: $arch
Maintainer: pg_calipers <https://github.com/devanshuDesai/pg_proven/issues>
Installed-Size: $(du -sk "$deb/usr" | cut -f1)
Depends: postgresql-$major, libc6 (>= $libc), libgcc-s1
Recommends: postgresql-$major-pgvector
Section: database
Priority: optional
Homepage: https://github.com/devanshuDesai/pg_proven
Description: exact nearest-neighbour index for pgvector columns
 An index access method for PostgreSQL $major. Its searches give the true nearest
 rows, or a share of them that you set, faster. It needs pgvector 0.8 or 1.0.
CONTROL
dpkg-deb --root-owner-group --build "$deb" "$out/${name}_${version}_$arch.deb"

# the tar file
tree=pg_calipers-$version-pg$major-linux-$machine
install -d "$work/$tree/lib" "$work/$tree/share/extension"
install -m 755 "$so" "$work/$tree/lib/"
install -m 644 "$ext"/pg_calipers* "$work/$tree/share/extension/"
install -m 644 LICENSE-MIT LICENSE-APACHE "$work/$tree/"
sed "s/@MAJOR@/$major/; s/@LIBC@/$libc/" packaging/install.sh > "$work/$tree/install.sh"
chmod 755 "$work/$tree/install.sh"
tar -C "$work" --owner=0 --group=0 -czf "$out/$tree.tar.gz" "$tree"
ls -l "$out"
