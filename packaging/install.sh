#!/bin/sh
# Installs pg_calipers for PostgreSQL @MAJOR@ into the server whose pg_config you name (the first in PATH if you name none):
#
#   ./install.sh [/usr/pgsql-@MAJOR@/bin/pg_config]
#
# It needs the right to write to that server's directories. Then, in each database, as a superuser: CREATE EXTENSION pg_calipers; or, after
# an upgrade: restart the server if pg_calipers is in its shared_preload_libraries (if not, connect again), then ALTER EXTENSION pg_calipers UPDATE;
# It needs a C library of version @LIBC@ or newer. The two directories can also stay where they are: PostgreSQL 18 finds them
# with extension_control_path = '$system:DIR/share' and dynamic_library_path = '$libdir:DIR/lib'.
set -e
config=${1:-pg_config}
here=$(cd "$(dirname "$0")" && pwd)
case $("$config" --version) in
  "PostgreSQL @MAJOR@"[.a-z]*) ;;
  *) echo "this package is for PostgreSQL @MAJOR@, and $config is of $("$config" --version)" >&2; exit 1 ;;
esac
lib=$("$config" --pkglibdir)
ext=$("$config" --sharedir)/extension
# (every file is written beside the old one first, and then each takes its name: a copy that fails leaves the old version whole, and a
# server that has the old library open keeps it. Each command stands alone: set -e does not see one that fails before an &&)
undo() {
  status=$?
  rm -f "$lib/pg_calipers.so.new" "$ext"/pg_calipers*.new 2>/dev/null || true
  if [ $status -ne 0 ]; then echo "pg_calipers was NOT installed in $lib and $ext" >&2; fi
  exit $status
}
trap undo EXIT
install -m 755 "$here/lib/pg_calipers.so" "$lib/pg_calipers.so.new"
for f in "$here"/share/extension/pg_calipers*; do
  install -m 644 "$f" "$ext/$(basename "$f").new"
done
for f in "$here"/share/extension/pg_calipers*; do
  mv -f "$ext/$(basename "$f").new" "$ext/$(basename "$f")"
done
mv -f "$lib/pg_calipers.so.new" "$lib/pg_calipers.so"
echo "installed in $lib and $ext"
