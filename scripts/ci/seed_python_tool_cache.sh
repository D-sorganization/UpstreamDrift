#!/usr/bin/env bash
# Seed the job-local Python tool cache from the runner's persistent tool cache.
#
# Canary only (.github/workflows/ci-standard.yml, job `code-quality`); every
# other workflow is deliberately untouched.
#
# Copy/reflink, never hard links: a hard-linked interpreter tree stays writable
# through the job path by the same runner user, so a job could mutate the
# persistent cache bytes or metadata. The job must receive its own inodes.
#
# Validate before publishing: the interpreter is imported into a staging path,
# executed there, and matched against scripts/ci/python_toolcache_seed_manifest.txt.
# Only then is the tree renamed into place and the sibling <arch>.complete
# marker (which setup-python's tool cache requires before it trusts a cached
# tool) published by a second rename, marker last, so setup-python can never
# observe a partial tree or a marker for an unverified tree.
#
# Fail closed: every unmet prerequisite ends the step with a single
# "PREREQUISITE MISSING (<reason>): ..." message naming what is missing. Errors
# are not swallowed and the job does not continue as if the seed had succeeded.
# The host lane, where the effective destination is the shared source root,
# copies nothing but still locates the approved interpreter, pins its version
# and architecture to the manifest, and requires setup-python's sibling
# <arch>.complete marker; a cache setup-python would not trust fails here
# instead of silently falling back to a network download.
#
# Usage:
#   seed_python_tool_cache.sh [--source DIR] [--dest DIR] [--manifest FILE]
#                             [--staging DIR] [--dockerenv PATH]
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "${script_dir}/../.." && pwd)
manifest="${repo_root}/scripts/ci/python_toolcache_seed_manifest.txt"

# Prints "version machine" the way a real interpreter would; the fake in
# tests/ci/test_python_toolcache_seed.py answers with pinned values.
PROBE_PROGRAM="import platform, sys; print('.'.join(str(p) for p in sys.version_info[:3]), platform.machine())"

source_root=""
dest_root=""
staging_root=""
dockerenv="/.dockerenv"
staging_created=no
created_dirs=()

fail() {
  printf 'PREREQUISITE MISSING (%s): %s\n' "$1" "$2" >&2
  exit 1
}

rollback() {
  local index path
  if [ "${staging_created}" = yes ] && [ -n "${staging_root}" ]; then
    rm -rf -- "${staging_root}"
  fi
  # Directories are recorded parent-last, so walk them in reverse. rmdir only
  # removes a directory that is still empty, so verified trees survive.
  for ((index = ${#created_dirs[@]} - 1; index >= 0; index--)); do
    path="${created_dirs[index]}"
    rmdir -- "${path}" 2>/dev/null || true
  done
}

on_exit() {
  local status=$?
  trap - EXIT
  if [ "${status}" -ne 0 ]; then
    rollback
  fi
  exit "${status}"
}
trap on_exit EXIT

now_ms() {
  local stamp
  stamp=$(date +%s%3N 2>/dev/null) || stamp=""
  case "${stamp}" in
    '' | *[!0-9]*) stamp=$(($(date +%s) * 1000)) ;;
  esac
  printf '%s' "${stamp}"
}

strip_trailing_slash() {
  local value="$1"
  while [ "${value}" != "/" ] && [ "${value%/}" != "${value}" ]; do
    value="${value%/}"
  done
  printf '%s' "${value}"
}

canon() {
  local resolved
  if resolved=$(realpath -m -- "$1" 2>/dev/null); then
    printf '%s' "${resolved}"
  else
    printf '%s' "$1"
  fi
}

dev_of() {
  local dev
  if dev=$(stat -c %d -- "$1" 2>/dev/null); then
    :
  elif dev=$(stat -f %d -- "$1" 2>/dev/null); then
    :
  else
    dev=""
  fi
  printf '%s' "${dev}"
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --source | --dest | --manifest | --staging | --dockerenv)
      [ "$#" -ge 2 ] || {
        printf 'usage: seed_python_tool_cache.sh [--source DIR] [--dest DIR] [--manifest FILE] [--staging DIR] [--dockerenv PATH]\n' >&2
        exit 2
      }
      case "$1" in
        --source) source_root="$2" ;;
        --dest) dest_root="$2" ;;
        --manifest) manifest="$2" ;;
        --staging) staging_root="$2" ;;
        --dockerenv) dockerenv="$2" ;;
      esac
      shift 2
      ;;
    *)
      printf 'usage: seed_python_tool_cache.sh [--source DIR] [--dest DIR] [--manifest FILE] [--staging DIR] [--dockerenv PATH]\n' >&2
      exit 2
      ;;
  esac
done
t_start=$(now_ms)

# --------------------------------------------------------------------------
# Manifest: the approved Python version and architecture.
# --------------------------------------------------------------------------
[ -f "${manifest}" ] ||
  fail manifest "approved-interpreter manifest not found at ${manifest}"

approved_version=""
approved_arch=""
while IFS= read -r raw || [ -n "${raw}" ]; do
  line=${raw%$'\r'}
  line="${line#"${line%%[![:space:]]*}"}"
  [ -n "${line}" ] || continue
  case "${line}" in
    '#'*) continue ;;
  esac
  key="${line%%=*}"
  value="${line#*=}"
  case "${key}" in
    python_version)
      [ -z "${approved_version}" ] ||
        fail manifest "duplicate manifest key '${key}' in ${manifest}"
      approved_version="${value}"
      ;;
    architecture)
      [ -z "${approved_arch}" ] ||
        fail manifest "duplicate manifest key '${key}' in ${manifest}"
      approved_arch="${value}"
      ;;
    *) fail manifest "unknown manifest key '${key}' in ${manifest}" ;;
  esac
done < "${manifest}"

[ -n "${approved_version}" ] ||
  fail manifest "manifest ${manifest} does not name python_version"
[ -n "${approved_arch}" ] ||
  fail manifest "manifest ${manifest} does not name architecture"
[[ "${approved_version}" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?$ ]] ||
  fail manifest "manifest python_version '${approved_version}' in ${manifest} is not MAJOR.MINOR[.PATCH]"
[[ "${approved_arch}" =~ ^(x64|x86|arm64)$ ]] ||
  fail manifest "manifest architecture '${approved_arch}' in ${manifest} is not one of x64, x86, arm64"

# --------------------------------------------------------------------------
# Source and effective destination.
# --------------------------------------------------------------------------
if [ -z "${source_root}" ]; then
  if [ -n "${RUNNER_TOOL_CACHE:-}" ]; then
    source_root="${RUNNER_TOOL_CACHE}"
  elif [ -n "${RUNNER_WORKSPACE:-}" ]; then
    source_root="${RUNNER_WORKSPACE}/../_tool"
  else
    fail source "no seed source: neither --source nor RUNNER_TOOL_CACHE nor RUNNER_WORKSPACE is set"
  fi
fi
if [ -z "${dest_root}" ]; then
  if [ -e "${dockerenv}" ]; then
    # Container lane: the next step redirects RUNNER_TOOL_CACHE here, so this is
    # the directory setup-python will actually read.
    [ -n "${RUNNER_TEMP:-}" ] ||
      fail destination "container lane needs RUNNER_TEMP to resolve the job-local tool cache"
    dest_root="${RUNNER_TEMP}/hostedtoolcache"
  elif [ -n "${RUNNER_TOOL_CACHE:-}" ]; then
    dest_root="${RUNNER_TOOL_CACHE}"
  else
    fail destination "cannot resolve the effective tool cache: RUNNER_TOOL_CACHE is unset and --dest was not given"
  fi
fi
source_root=$(strip_trailing_slash "${source_root}")
dest_root=$(strip_trailing_slash "${dest_root}")

# The host lane resolves the effective destination to the shared source root:
# setup-python then reads the persistent cache directly, so nothing is copied,
# but the cached interpreter still has to be the approved one and still has to
# carry setup-python's completion marker. Otherwise setup-python silently falls
# back to a network download while this step would have reported success.
no_op=no
if [ "$(canon "${source_root}")" = "$(canon "${dest_root}")" ]; then
  no_op=yes
fi

# --------------------------------------------------------------------------
# Locate the approved interpreter inside the persistent cache. The host no-op
# path and the copy path share this selection so both resolve the same patch.
# --------------------------------------------------------------------------
resolved_version=""
case "${approved_version}" in
  *.*.*)
    if [ -d "${source_root}/Python/${approved_version}/${approved_arch}" ]; then
      resolved_version="${approved_version}"
    fi
    ;;
  *)
    best=""
    for candidate in "${source_root}"/Python/"${approved_version}".*/"${approved_arch}"; do
      [ -d "${candidate}" ] || continue
      name=$(basename -- "$(dirname -- "${candidate}")")
      if [ -z "${best}" ] ||
        [ "$(printf '%s\n%s\n' "${best}" "${name}" | sort -V | tail -1)" = "${name}" ]; then
        best="${name}"
      fi
    done
    resolved_version="${best}"
    ;;
esac
[ -n "${resolved_version}" ] ||
  fail source-interpreter "no ${approved_arch} interpreter for Python ${approved_version} under ${source_root}/Python/${approved_version}* (approved by ${manifest}); import the pinned interpreter into the runner tool cache before enabling this canary"
origin="${source_root}/Python/${resolved_version}/${approved_arch}"

# Runs an interpreter tree's python3 and pins its reported version and machine
# against the manifest. $1 is the interpreter, $2 the label used in messages.
# Prints nothing; sets reported_version and reported_machine.
verify_interpreter() {
  local probe="$1" label="$2" probe_out
  [ -x "${probe}" ] ||
    fail version-verify "${label} interpreter ${probe} is not executable, so the approved version cannot be confirmed"
  if ! probe_out=$("${probe}" -c "${PROBE_PROGRAM}" 2>&1); then
    fail version-verify "${label} interpreter ${probe} did not run (output: ${probe_out:-<empty>}); ${manifest} approves Python ${approved_version} ${approved_arch}"
  fi
  reported_version="${probe_out%% *}"
  reported_machine="${probe_out##* }"
  [[ "${reported_version}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] ||
    fail version-verify "${label} interpreter ${probe} reported '${reported_version}' instead of a version; ${manifest} approves Python ${approved_version} ${approved_arch}"
  case "${approved_version}" in
    *.*.*)
      # Exact patch pin: the interpreter must report that version verbatim.
      [ "${reported_version}" = "${approved_version}" ] ||
        fail version-verify "${label} interpreter reports ${reported_version} but ${manifest} approves exactly ${approved_version}"
      ;;
    *)
      # Series approval: the interpreter must report a patch of that series.
      [ "${reported_version%.*}" = "${approved_version}" ] ||
        fail version-verify "${label} interpreter reports ${reported_version} but ${manifest} approves Python ${approved_version}"
      ;;
  esac
  case "${reported_machine}" in
    x86_64 | amd64) reported_arch="x64" ;;
    aarch64 | arm64) reported_arch="arm64" ;;
    i386 | i686) reported_arch="x86" ;;
    *) reported_arch="${reported_machine}" ;;
  esac
  [ "${reported_arch}" = "${approved_arch}" ] ||
    fail architecture-verify "${label} interpreter reports machine '${reported_machine}' (${reported_arch}) but ${manifest} approves ${approved_arch}"
}

if [ "${no_op}" = yes ]; then
  verify_interpreter "${origin}/bin/python3" shared-cache
  shared_marker="${source_root}/Python/${resolved_version}/${approved_arch}.complete"
  [ -f "${shared_marker}" ] ||
    fail marker "shared tool cache ${source_root} has no ${approved_arch}.complete marker for Python ${resolved_version} (expected ${shared_marker}), so setup-python would not trust the cached interpreter and would download one; publish the marker before enabling this canary"
  marker_version=""
  { IFS= read -r marker_version < "${shared_marker}"; } 2>/dev/null || true
  marker_version="${marker_version%$'\r'}"
  marker_version="${marker_version#"${marker_version%%[![:space:]]*}"}"
  if [ -n "${marker_version}" ] && [ "${marker_version}" != "${resolved_version}" ]; then
    fail marker "shared tool cache marker ${shared_marker} names ${marker_version} but the verified interpreter lives under ${resolved_version}"
  fi
  printf 'UD-SEED no-op: effective destination %s is the shared source root, so setup-python already reads the cached interpreter directly and no copy is needed; verified %s reports %s %s and marker %s exists\n' \
    "${dest_root}" "${origin}" "${reported_version}" "${reported_machine}" "${shared_marker}"
  exit 0
fi

# --------------------------------------------------------------------------
# Staging, on the destination's device so the publish is one atomic rename.
# --------------------------------------------------------------------------
if [ -z "${staging_root}" ]; then
  staging_root="${dest_root}.ud-seed-staging"
fi
[ ! -e "${staging_root}" ] ||
  fail staging "staging path already exists at ${staging_root} (leftover from an aborted seed); remove it explicitly"
mkdir -p -- "${staging_root}/Python/${resolved_version}" ||
  fail staging "cannot create the staging path ${staging_root}/Python/${resolved_version}"
staging_created=yes

if [ ! -d "${dest_root}" ]; then
  mkdir -p -- "${dest_root}" ||
    fail destination "cannot create the job-local tool cache root ${dest_root}"
  created_dirs+=("${dest_root}")
fi

dest_dev=$(dev_of "${dest_root}")
staging_dev=$(dev_of "${staging_root}")
if [ -z "${dest_dev}" ] || [ -z "${staging_dev}" ] || [ "${dest_dev}" != "${staging_dev}" ]; then
  fail atomic-publish "staging ${staging_root} and destination ${dest_root} are on different devices (dev ${staging_dev:-unavailable} vs ${dest_dev:-unavailable}), so publishing could not be atomic"
fi

staged_tree="${staging_root}/Python/${resolved_version}/${approved_arch}"

# Reflink where the destination filesystem supports it: copy-on-write blocks but
# private inodes, so the job still owns its metadata. The probe must clone a
# regular file with content — cloning an empty directory succeeds on filesystems
# that refuse file extents. -P keeps symlinks intact and does not preserve hard
# links, so no regular file in the job tree shares an inode with the persistent
# cache.
reflink_supported=no
probe_src="${staging_root}/.reflink-probe-src"
if printf 'ud-seed\n' > "${probe_src}" &&
  cp -PRp --reflink=always -- "${probe_src}" "${staging_root}/.reflink-probe-dst" 2>/dev/null; then
  reflink_supported=yes
fi
rm -f -- "${probe_src}" "${staging_root}/.reflink-probe-dst"

if [ "${reflink_supported}" = yes ]; then
  copy_method="reflink"
  cp -PRp --reflink=always -- "${origin}" "${staging_root}/Python/${resolved_version}/" ||
    fail copy "reflink import of ${origin} into ${staged_tree} failed"
else
  copy_method="copy"
  cp -PRp -- "${origin}" "${staging_root}/Python/${resolved_version}/" ||
    fail copy "recursive copy of ${origin} into ${staged_tree} failed"
fi
t_copy=$(now_ms)

# --------------------------------------------------------------------------
# Verify the staged interpreter before anything becomes visible to setup-python.
# --------------------------------------------------------------------------
probe="${staged_tree}/bin/python3"
verify_interpreter "${probe}" staged
t_verify=$(now_ms)

timestamp=$(date -u +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || printf 'unknown')
{
  printf 'schema=ud-toolcache-seed/v1\n'
  printf 'source=%s\n' "${origin}"
  printf 'python_version=%s\n' "${resolved_version}"
  printf 'approved_version=%s\n' "${approved_version}"
  printf 'architecture=%s\n' "${approved_arch}"
  printf 'reported_machine=%s\n' "${reported_machine}"
  printf 'method=%s\n' "${copy_method}"
  printf 'verified_utc=%s\n' "${timestamp}"
} > "${staged_tree}/.ud-seed-complete" ||
  fail marker "cannot write the completion marker into ${staged_tree}"

# --------------------------------------------------------------------------
# Publish atomically: tree first, then the sibling <arch>.complete marker that
# setup-python's tool cache checks before it trusts a cached tool. Marker last,
# so a marker can never point at an absent or unverified tree.
# --------------------------------------------------------------------------
target="${dest_root}/Python/${resolved_version}/${approved_arch}"
completion_marker="${dest_root}/Python/${resolved_version}/${approved_arch}.complete"
if [ -e "${target}" ]; then
  fail destination-reuse "destination ${target} already exists; refusing to overwrite or reuse a tree this run did not verify"
fi
if [ -e "${completion_marker}" ]; then
  fail destination-reuse "completion marker ${completion_marker} already exists; refusing to let setup-python trust a tree this run did not verify"
fi
if [ ! -d "${dest_root}/Python" ]; then
  mkdir -p -- "${dest_root}/Python" ||
    fail publish "cannot create ${dest_root}/Python"
  created_dirs+=("${dest_root}/Python")
fi
version_dir="${dest_root}/Python/${resolved_version}"
if [ ! -d "${version_dir}" ]; then
  mkdir -p -- "${version_dir}" ||
    fail publish "cannot create ${version_dir}"
  created_dirs+=("${version_dir}")
fi
mv -- "${staged_tree}" "${target}" ||
  fail publish "atomic rename of ${staged_tree} to ${target} failed"
marker_tmp="${completion_marker}.ud-seed-tmp"
if ! printf '%s\n' "${resolved_version}" > "${marker_tmp}"; then
  rm -rf -- "${target}"
  fail marker "cannot write the completion marker ${marker_tmp}"
fi
if ! mv -- "${marker_tmp}" "${completion_marker}"; then
  rm -f -- "${marker_tmp}"
  rm -rf -- "${target}"
  fail publish "atomic rename of ${marker_tmp} to ${completion_marker} failed"
fi
rm -rf -- "${staging_root}"
staging_created=no
t_publish=$(now_ms)

printf 'UD-SEED published: %s method=%s source=%s version=%s arch=%s marker=%s sibling_marker=%s\n' \
  "${target}" "${copy_method}" "${origin}" "${resolved_version}" "${approved_arch}" \
  "${target}/.ud-seed-complete" "${completion_marker}"
printf 'UD-SEED timing: copy_ms=%s verify_ms=%s publish_ms=%s total_ms=%s\n' \
  "$((t_copy - t_start))" "$((t_verify - t_copy))" "$((t_publish - t_verify))" \
  "$((t_publish - t_start))"
