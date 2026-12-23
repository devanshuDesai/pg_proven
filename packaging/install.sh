#!/bin/sh
# Installs pg_proven for PostgreSQL @MAJOR@ into the server whose pg_config you name (the first in PATH if you name none):
#
#   ./install.sh [/usr/pgsql-@MAJOR@/bin/pg_config]
#
# Then, in each database, as a superuser: CREATE EXTENSION pg_proven; (or, after an upgrade: ALTER EXTENSION pg_proven UPDATE;)
# It needs a C library of version @LIBC@ or newer. The two directories can also stay where they are: PostgreSQL 18 finds them
# with extension_control_path = '$system:DIR/share' and dynamic_library_path = '$libdir:DIR/lib'.
set -e
config=${1:-pg_config}
here=$(cd "$(dirname "$0")" && pwd)
case $("$config" --version) in
  "PostgreSQL @MAJOR@"[.a-z]*) ;;
  *) echo "this package is for PostgreSQL @MAJOR@, and $config is of $("$config" --version)" >&2; exit 1 ;;
esac
lib=$("$config" --pkglibdir) ext=$("$config" --sharedir)/extension
# (each file is written beside the old one and then takes its name: a server that has the old library open keeps it)
for f in "$here"/share/extension/pg_proven*; do
  install -m 644 "$f" "$ext/$(basename "$f").new" && mv "$ext/$(basename "$f").new" "$ext/$(basename "$f")"
done
install -m 755 "$here/lib/pg_proven.so" "$lib/pg_proven.so.new" && mv "$lib/pg_proven.so.new" "$lib/pg_proven.so"
echo "installed in $lib and $ext"
